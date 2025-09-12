#!/usr/bin/env python3
"""
Add device fix to existing trained LLaMA model without retraining
"""

# =============================================================================
# QUICK FIX: Add Device Handling to Existing Code
# =============================================================================

def add_device_fix_existing():
    """
    Add device fix to your existing trained model code
    """
    print("""
🔧 ADDING DEVICE FIX TO EXISTING TRAINED MODEL
==============================================

# Your existing code (keep everything the same until generation):
model_name = "meta-llama/Llama-3.1-8B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name, ...)
model = AutoModelForCausalLM.from_pretrained(model_name, ...)

# ADD THIS: Check device
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# MODIFY YOUR GENERATION FUNCTION: Add device handling
def generate_response(prompt, max_length=512, temperature=0.7):
    # Your existing prompt formatting
    formatted_prompt = f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    
    # Your existing tokenization
    inputs = tokenizer(formatted_prompt, return_tensors="pt")
    
    # ADD THIS LINE: Fix device mismatch
    if torch.cuda.is_available():
        inputs = {k: v.to("cuda:0") for k, v in inputs.items()}
    
    # Your existing generation code (unchanged)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            temperature=temperature,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
    
    # Your existing response decoding (unchanged)
    full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    assistant_start = "<|start_header_id|>assistant<|end_header_id|>\n\n"
    
    if assistant_start in full_response:
        response = full_response.split(assistant_start)[-1].strip()
    else:
        response = full_response.replace(formatted_prompt, "").strip()
    
    return response

# Now test with your existing trained model
response = generate_response("What is machine learning?")
print(f"LLaMA: {response}")
""")

# =============================================================================
# MINIMAL CHANGES TO YOUR EXISTING CODE
# =============================================================================

def minimal_changes():
    """
    Show minimal changes needed to your existing code
    """
    print("""
📝 MINIMAL CHANGES TO YOUR EXISTING CODE
========================================

# 1. ADD THIS LINE after your model loading:
device = "cuda" if torch.cuda.is_available() else "cpu"

# 2. MODIFY your generation function by adding this line:
# Before: inputs = tokenizer(formatted_prompt, return_tensors="pt")
# After: 
inputs = tokenizer(formatted_prompt, return_tensors="pt")
if torch.cuda.is_available():
    inputs = {k: v.to("cuda:0") for k, v in inputs.items()}

# That's it! No retraining needed.
""")

# =============================================================================
# COMPLETE EXAMPLE WITH YOUR EXISTING MODEL
# =============================================================================

def complete_example():
    """
    Complete example showing how to add device fix to existing model
    """
    print("""
🚀 COMPLETE EXAMPLE: Adding Device Fix to Existing Model
========================================================

# Your existing imports (keep these)
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from huggingface_hub import login

# Your existing authentication (keep this)
login(token="YOUR_TOKEN_HERE")

# Your existing model loading (keep this)
model_name = "meta-llama/Llama-3.1-8B-Instruct"
quantization_config = BitsAndBytesConfig(...)
tokenizer = AutoTokenizer.from_pretrained(...)
model = AutoModelForCausalLM.from_pretrained(...)

# ADD THIS: Device check
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# MODIFY YOUR GENERATION FUNCTION: Add device handling
def chat_with_llama(prompt, max_length=512, temperature=0.7):
    # Your existing prompt formatting (unchanged)
    formatted_prompt = f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    
    # Your existing tokenization (unchanged)
    inputs = tokenizer(formatted_prompt, return_tensors="pt")
    
    # ADD THIS: Fix device mismatch
    if torch.cuda.is_available():
        inputs = {k: v.to("cuda:0") for k, v in inputs.items()}
    
    # Your existing generation (unchanged)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            temperature=temperature,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
    
    # Your existing response processing (unchanged)
    full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    assistant_start = "<|start_header_id|>assistant<|end_header_id|>\n\n"
    
    if assistant_start in full_response:
        response = full_response.split(assistant_start)[-1].strip()
    else:
        response = full_response.replace(formatted_prompt, "").strip()
    
    return response

# Test with your existing trained model
response = chat_with_llama("What is machine learning?")
print(f"LLaMA: {response}")
""")

# =============================================================================
# ONE-LINER FIX
# =============================================================================

def one_liner_fix():
    """
    Show the one-liner fix
    """
    print("""
⚡ ONE-LINER FIX
================

# Find this line in your existing code:
inputs = tokenizer(formatted_prompt, return_tensors="pt")

# Replace it with:
inputs = tokenizer(formatted_prompt, return_tensors="pt")
if torch.cuda.is_available():
    inputs = {k: v.to("cuda:0") for k, v in inputs.items()}

# That's it! Your trained model will work without retraining.
""")

# =============================================================================
# VERIFICATION
# =============================================================================

def verify_fix():
    """
    Show how to verify the fix works
    """
    print("""
✅ VERIFICATION
===============

# After adding the device fix, test with:

# 1. Simple test
response = generate_response("Hello!")
print(f"Response: {response}")

# 2. Check for device errors
try:
    response = generate_response("What is AI?")
    print("✅ No device errors!")
    print(f"Response: {response}")
except RuntimeError as e:
    if "Expected all tensors to be on the same device" in str(e):
        print("❌ Device error still exists")
    else:
        print(f"Different error: {e}")

# 3. Interactive test
while True:
    user_input = input("You: ")
    if user_input.lower() == 'quit':
        break
    response = generate_response(user_input)
    print(f"LLaMA: {response}")
""")

# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("🔧 Adding Device Fix to Existing Trained Model")
    print("=" * 50)
    
    # Show quick fix
    add_device_fix_existing()
    
    # Show minimal changes
    minimal_changes()
    
    # Show complete example
    complete_example()
    
    # Show one-liner fix
    one_liner_fix()
    
    # Show verification
    verify_fix()
    
    print("\n💡 SUMMARY:")
    print("- No retraining needed")
    print("- Just add device handling to input tensors")
    print("- Your trained model will work perfectly")
