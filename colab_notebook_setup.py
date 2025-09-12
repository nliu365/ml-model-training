#!/usr/bin/env python3
"""
Google Colab Notebook Setup for Llama-3.1-8B-Instruct
Copy and paste these cells into your Colab notebook
"""

# =============================================================================
# CELL 1: Install Required Packages
# =============================================================================

"""
!pip install torch transformers accelerate bitsandbytes sentencepiece protobuf
!pip install --upgrade huggingface_hub
"""

# =============================================================================
# CELL 2: Import Libraries and Setup
# =============================================================================

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import warnings
warnings.filterwarnings("ignore")

# Check GPU
print(f"🎮 GPU Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"🎮 GPU: {torch.cuda.get_device_name(0)}")
    print(f"💾 GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# =============================================================================
# CELL 3: Configure Quantization (Memory Optimization)
# =============================================================================

# 4-bit quantization for memory efficiency
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4"
)

# =============================================================================
# CELL 4: Load Model and Tokenizer
# =============================================================================

model_name = "meta-llama/Llama-3.1-8B-Instruct"

print("📥 Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    model_name,
    trust_remote_code=True
)

print("📥 Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=quantization_config,
    device_map="auto",
    trust_remote_code=True,
    torch_dtype=torch.float16
)

print("✅ Model loaded successfully!")

# =============================================================================
# CELL 5: Create Generation Function
# =============================================================================

def generate_response(prompt, max_length=512, temperature=0.7):
    """Generate response from Llama model"""
    
    # Format prompt for Llama
    formatted_prompt = f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    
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
    
    # Extract only the assistant's response
    assistant_start = "<|start_header_id|>assistant<|end_header_id|>\n\n"
    if assistant_start in full_response:
        response = full_response.split(assistant_start)[-1].strip()
    else:
        response = full_response.replace(formatted_prompt, "").strip()
    
    return response

# =============================================================================
# CELL 6: Test the Model
# =============================================================================

# Test with a simple question
test_prompt = "Explain machine learning in simple terms."
print(f"🤖 Testing with: '{test_prompt}'")
print("-" * 50)

response = generate_response(test_prompt)
print(f"📝 Response:\n{response}")

# =============================================================================
# CELL 7: Interactive Chat Interface
# =============================================================================

def interactive_chat():
    """Interactive chat with Llama"""
    print("💬 Interactive Chat with Llama-3.1-8B-Instruct")
    print("Type 'quit' to exit\n")
    
    while True:
        user_input = input("👤 You: ")
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("👋 Goodbye!")
            break
        
        print("🤖 Llama is thinking...")
        response = generate_response(user_input)
        print(f"🤖 Llama: {response}\n")

# Run interactive chat
interactive_chat()

# =============================================================================
# CELL 8: Memory Management (Optional)
# =============================================================================

def clear_memory():
    """Clear GPU memory"""
    import gc
    
    # Clear model from memory
    global model, tokenizer
    del model, tokenizer
    
    # Clear cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # Garbage collection
    gc.collect()
    
    print("🧹 Memory cleared!")

# Uncomment to clear memory when done
# clear_memory()

# =============================================================================
# CELL 9: Alternative - Using Hugging Face Inference API (No Local Loading)
# =============================================================================

"""
# If you want to use Hugging Face Inference API instead of loading locally
import requests

def query_hf_api(prompt, api_token="YOUR_HF_TOKEN"):
    API_URL = "https://api-inference.huggingface.co/models/meta-llama/Llama-3.1-8B-Instruct"
    headers = {"Authorization": f"Bearer {api_token}"}
    
    def query(payload):
        response = requests.post(API_URL, headers=headers, json=payload)
        return response.json()
    
    output = query({
        "inputs": prompt,
        "parameters": {
            "max_length": 512,
            "temperature": 0.7
        }
    })
    
    return output[0]["generated_text"]

# Usage
response = query_hf_api("What is machine learning?")
print(response)
"""

# =============================================================================
# CELL 10: Batch Processing Example
# =============================================================================

def batch_process(prompts):
    """Process multiple prompts in batch"""
    responses = []
    
    for i, prompt in enumerate(prompts):
        print(f"Processing {i+1}/{len(prompts)}: {prompt[:50]}...")
        response = generate_response(prompt)
        responses.append(response)
    
    return responses

# Example batch processing
batch_prompts = [
    "What is artificial intelligence?",
    "Explain quantum computing",
    "How does blockchain work?"
]

# Uncomment to run batch processing
# batch_responses = batch_process(batch_prompts)
# for prompt, response in zip(batch_prompts, batch_responses):
#     print(f"Q: {prompt}")
#     print(f"A: {response}\n")
