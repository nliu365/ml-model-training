#!/usr/bin/env python3
"""
Fix for LLaMA chat function - proper prompt formatting
"""

# =============================================================================
# FIXED LLaMA CHAT FUNCTION
# =============================================================================

def fixed_llama_chat():
    """
    Fixed LLaMA chat function with proper prompt formatting
    """
    print("""
🔧 FIXED LLaMA CHAT FUNCTION
============================

# Replace your chat_with_model function with this:

def chat_with_model(prompt, max_length=512, temperature=0.7):
    # Format prompt for LLaMA (this is the key fix!)
    formatted_prompt = f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    
    # Tokenize the formatted prompt
    inputs = tokenizer(formatted_prompt, return_tensors="pt")
    
    # Move to device
    if torch.cuda.is_available():
        inputs = {k: v.to("cuda:0") for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,  # Use **inputs instead of inputs
            max_length=max_length,
            temperature=temperature,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
    
    # Decode the full response
    full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Extract only the assistant's response
    assistant_start = "<|start_header_id|>assistant<|end_header_id|>\n\n"
    if assistant_start in full_response:
        response = full_response.split(assistant_start)[-1].strip()
    else:
        response = full_response.replace(formatted_prompt, "").strip()
    
    return response

# Your interactive chat function (keep this as is)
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

# Start the chat
interactive_chat()
""")

# =============================================================================
# DEBUGGING VERSION
# =============================================================================

def debugging_version():
    """
    Debugging version to see what's happening
    """
    print("""
🐛 DEBUGGING VERSION
====================

# Add this debugging version to see what's happening:

def chat_with_model_debug(prompt, max_length=512, temperature=0.7):
    print(f"🔍 Debug: Original prompt: '{prompt}'")
    
    # Format prompt for LLaMA
    formatted_prompt = f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    print(f"🔍 Debug: Formatted prompt: '{formatted_prompt}'")
    
    # Tokenize
    inputs = tokenizer(formatted_prompt, return_tensors="pt")
    print(f"🔍 Debug: Input shape: {inputs['input_ids'].shape}")
    
    # Move to device
    if torch.cuda.is_available():
        inputs = {k: v.to("cuda:0") for k, v in inputs.items()}
        print("🔍 Debug: Moved inputs to CUDA")
    
    print("🔍 Debug: Generating response...")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            temperature=temperature,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
    
    print(f"🔍 Debug: Output shape: {outputs.shape}")
    
    # Decode
    full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"🔍 Debug: Full response: '{full_response}'")
    
    # Extract assistant response
    assistant_start = "<|start_header_id|>assistant<|end_header_id|>\n\n"
    if assistant_start in full_response:
        response = full_response.split(assistant_start)[-1].strip()
        print(f"🔍 Debug: Extracted response: '{response}'")
    else:
        response = full_response.replace(formatted_prompt, "").strip()
        print(f"🔍 Debug: Fallback response: '{response}'")
    
    return response

# Test with debugging
print("Testing with debugging...")
response = chat_with_model_debug("Hello, how are you?")
print(f"Final response: '{response}'")
""")

# =============================================================================
# SIMPLIFIED WORKING VERSION
# =============================================================================

def simplified_working_version():
    """
    Simplified working version
    """
    print("""
⚡ SIMPLIFIED WORKING VERSION
=============================

# Use this simplified version that should work:

def chat_with_model(prompt, max_length=200, temperature=0.7):
    # Format for LLaMA
    formatted_prompt = f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    
    # Tokenize
    inputs = tokenizer(formatted_prompt, return_tensors="pt")
    
    # Move to device
    if torch.cuda.is_available():
        inputs = {k: v.to("cuda:0") for k, v in inputs.items()}
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            temperature=temperature,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    
    # Decode and extract response
    full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Find the assistant's response
    if "<|start_header_id|>assistant<|end_header_id|>\n\n" in full_response:
        response = full_response.split("<|start_header_id|>assistant<|end_header_id|>\n\n")[-1].strip()
    else:
        response = full_response.replace(formatted_prompt, "").strip()
    
    return response

# Test it
print("Testing simplified version...")
response = chat_with_model("What is machine learning?")
print(f"Response: {response}")
""")

# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("🔧 Fixing LLaMA Chat Function")
    print("=" * 35)
    
    # Show the main fix
    fixed_llama_chat()
    
    # Show debugging version
    debugging_version()
    
    # Show simplified version
    simplified_working_version()
    
    print("\n💡 The main issues were:")
    print("1. Wrong prompt format for LLaMA")
    print("2. Using inputs instead of **inputs")
    print("3. Not extracting the assistant's response properly")
    print("4. Missing proper LLaMA conversation format")
