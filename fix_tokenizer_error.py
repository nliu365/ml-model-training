#!/usr/bin/env python3
"""
Fix for 'tokenizer' not defined error in LLaMA chat
"""

# =============================================================================
# COMPLETE WORKING CODE WITH GLOBAL VARIABLES
# =============================================================================

def complete_working_code():
    """
    Complete working code that ensures tokenizer and model are accessible
    """
    print("""
🔧 COMPLETE WORKING CODE (Copy-Paste Ready)
===========================================

# Install packages (if not already installed)
!pip install torch transformers accelerate bitsandbytes sentencepiece protobuf
!pip install --upgrade huggingface_hub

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

# Load model and tokenizer (GLOBAL VARIABLES)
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

# Generation function (uses global tokenizer and model)
def chat_with_model(prompt, max_length=512, temperature=0.7):
    # Format prompt for LLaMA
    formatted_prompt = f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    
    # Tokenize
    inputs = tokenizer(formatted_prompt, return_tensors="pt")
    
    # Move to device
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
    
    # Decode and extract response
    full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Extract assistant's response
    assistant_start = "<|start_header_id|>assistant<|end_header_id|>\n\n"
    if assistant_start in full_response:
        response = full_response.split(assistant_start)[-1].strip()
    else:
        response = full_response.replace(formatted_prompt, "").strip()
    
    return response

# Interactive chat function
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
                """)
                continue
            
            elif user_input == '':
                print("💭 Please enter a message...")
                continue
            
            # Generate response
            print("🤖 LLaMA is thinking...")
            response = chat_with_model(user_input)
            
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

# Test the model first
print("🧪 Testing model...")
test_response = chat_with_model("Hello, how are you?")
print(f"Test response: {test_response}")

# Start the interactive chat
interactive_chat()
""")

# =============================================================================
# FIX FOR EXISTING CODE
# =============================================================================

def fix_existing_code():
    """
    Fix for existing code that has the error
    """
    print("""
🔧 FIX FOR EXISTING CODE
========================

# If you already have your model loaded, make sure these are GLOBAL variables:

# 1. Make sure tokenizer and model are loaded as global variables
# (Not inside a function)

# 2. Add this check at the beginning of your interactive_chat function:

def interactive_chat():
    # Check if tokenizer and model are available
    if 'tokenizer' not in globals() or 'model' not in globals():
        print("❌ Error: Model not loaded. Please load the model first.")
        print("Run your model loading code before starting the chat.")
        return
    
    print("🦙 Interactive Chat with LLaMA-3.1-8B-Instruct")
    print("=" * 50)
    # ... rest of your code

# 3. Or pass tokenizer and model as parameters:

def interactive_chat_with_params(tokenizer, model):
    print("🦙 Interactive Chat with LLaMA-3.1-8B-Instruct")
    print("=" * 50)
    
    def chat_with_model(prompt, max_length=512, temperature=0.7):
        # Your chat function using the passed parameters
        formatted_prompt = f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        inputs = tokenizer(formatted_prompt, return_tensors="pt")
        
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
        
        full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        assistant_start = "<|start_header_id|>assistant<|end_header_id|>\n\n"
        
        if assistant_start in full_response:
            response = full_response.split(assistant_start)[-1].strip()
        else:
            response = full_response.replace(formatted_prompt, "").strip()
        
        return response
    
    # ... rest of your interactive chat code

# Call it with: interactive_chat_with_params(tokenizer, model)
""")

# =============================================================================
# DEBUGGING VERSION
# =============================================================================

def debugging_version():
    """
    Debugging version to check what's available
    """
    print("""
🐛 DEBUGGING VERSION
====================

# Add this debugging code to see what's available:

def debug_globals():
    print("🔍 Checking available variables...")
    
    # Check if tokenizer exists
    if 'tokenizer' in globals():
        print("✅ tokenizer is available")
        print(f"   Type: {type(tokenizer)}")
    else:
        print("❌ tokenizer is NOT available")
    
    # Check if model exists
    if 'model' in globals():
        print("✅ model is available")
        print(f"   Type: {type(model)}")
    else:
        print("❌ model is NOT available")
    
    # Check if device exists
    if 'device' in globals():
        print(f"✅ device is available: {device}")
    else:
        print("❌ device is NOT available")
    
    # List all available variables
    print("\n📋 All available variables:")
    for name, value in globals().items():
        if not name.startswith('_'):
            print(f"   {name}: {type(value)}")

# Run this to debug
debug_globals()
""")

# =============================================================================
# QUICK FIX
# =============================================================================

def quick_fix():
    """
    Quick fix for the immediate problem
    """
    print("""
⚡ QUICK FIX
============

# Add this at the beginning of your interactive_chat function:

def interactive_chat():
    # Quick fix: Check if variables exist
    try:
        # Test if tokenizer and model are available
        _ = tokenizer
        _ = model
        print("✅ Model and tokenizer are available")
    except NameError as e:
        print(f"❌ Error: {e}")
        print("💡 Please run your model loading code first!")
        print("Make sure tokenizer and model are loaded as global variables")
        return
    
    # Your existing interactive chat code here...
    print("🦙 Interactive Chat with LLaMA-3.1-8B-Instruct")
    # ... rest of your code
""")

# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("🔧 Fixing 'tokenizer' not defined error")
    print("=" * 45)
    
    # Show complete working code
    complete_working_code()
    
    # Show fix for existing code
    fix_existing_code()
    
    # Show debugging version
    debugging_version()
    
    # Show quick fix
    quick_fix()
    
    print("\n💡 The main issue is:")
    print("1. tokenizer and model are not loaded as global variables")
    print("2. They might be loaded inside a function")
    print("3. The interactive chat can't access them")
    print("\n🔧 Solution: Load model and tokenizer as global variables")
