#!/usr/bin/env python3
"""
Deploy Meta Llama-3.1-8B-Instruct to Google Colab
"""

# =============================================================================
# METHOD 1: Using Transformers Library (Recommended)
# =============================================================================

def deploy_llama_transformers():
    """
    Deploy Llama-3.1-8B-Instruct using Hugging Face Transformers
    """
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import warnings
    warnings.filterwarnings("ignore")
    
    print("🚀 Deploying Llama-3.1-8B-Instruct with Transformers...")
    
    # Model and tokenizer
    model_name = "meta-llama/Llama-3.1-8B-Instruct"
    
    print("📥 Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True
    )
    
    print("📥 Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,  # Use half precision to save memory
        device_map="auto",          # Automatically distribute across available devices
        trust_remote_code=True
    )
    
    print("✅ Model loaded successfully!")
    
    # Example usage
    def generate_response(prompt, max_length=512):
        """Generate response from the model"""
        inputs = tokenizer(prompt, return_tensors="pt")
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=max_length,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        return response
    
    # Test the model
    test_prompt = "What is machine learning?"
    print(f"\n🤖 Testing with prompt: '{test_prompt}'")
    response = generate_response(test_prompt)
    print(f"📝 Response: {response}")
    
    return model, tokenizer

# =============================================================================
# METHOD 2: Using Ollama (Alternative)
# =============================================================================

def deploy_llama_ollama():
    """
    Deploy Llama using Ollama (if available)
    """
    import subprocess
    import requests
    import json
    
    print("🚀 Deploying Llama with Ollama...")
    
    try:
        # Install Ollama (this might not work in Colab, but included for reference)
        print("📥 Installing Ollama...")
        subprocess.run(["curl", "-fsSL", "https://ollama.ai/install.sh", "sh"], check=True)
        
        # Pull the model
        print("📥 Pulling Llama model...")
        subprocess.run(["ollama", "pull", "llama3.1:8b"], check=True)
        
        # Test the model
        def generate_with_ollama(prompt):
            url = 'http://localhost:11434/api/generate'
            data = {
                "model": "llama3.1:8b",
                "prompt": prompt,
                "stream": False
            }
            
            response = requests.post(url, json=data)
            return response.json()['response']
        
        test_prompt = "What is machine learning?"
        response = generate_with_ollama(test_prompt)
        print(f"📝 Response: {response}")
        
    except Exception as e:
        print(f"❌ Ollama deployment failed: {e}")
        print("💡 Ollama might not work in Google Colab. Use Method 1 instead.")

# =============================================================================
# METHOD 3: Using vLLM (High Performance)
# =============================================================================

def deploy_llama_vllm():
    """
    Deploy Llama using vLLM for high performance inference
    """
    try:
        from vllm import LLM, SamplingParams
        
        print("🚀 Deploying Llama with vLLM...")
        
        # Initialize the LLM
        llm = LLM(
            model="meta-llama/Llama-3.1-8B-Instruct",
            tensor_parallel_size=1,  # Adjust based on available GPUs
            gpu_memory_utilization=0.8,
            trust_remote_code=True
        )
        
        # Define sampling parameters
        sampling_params = SamplingParams(
            temperature=0.7,
            top_p=0.9,
            max_tokens=512
        )
        
        # Generate responses
        def generate_with_vllm(prompt):
            outputs = llm.generate([prompt], sampling_params)
            return outputs[0].outputs[0].text
        
        # Test
        test_prompt = "What is machine learning?"
        response = generate_with_vllm(test_prompt)
        print(f"📝 Response: {response}")
        
        return llm
        
    except ImportError:
        print("❌ vLLM not installed. Installing...")
        import subprocess
        subprocess.run(["pip", "install", "vllm"], check=True)
        print("✅ vLLM installed. Please restart the runtime and run again.")

# =============================================================================
# COLAB-SPECIFIC SETUP
# =============================================================================

def setup_colab_environment():
    """
    Set up Google Colab environment for Llama deployment
    """
    print("🔧 Setting up Colab environment...")
    
    # Install required packages
    import subprocess
    import sys
    
    packages = [
        "torch",
        "transformers",
        "accelerate",
        "bitsandbytes",
        "sentencepiece",
        "protobuf"
    ]
    
    for package in packages:
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", package], 
                         check=True, capture_output=True)
            print(f"✅ {package} installed")
        except subprocess.CalledProcessError:
            print(f"⚠️ {package} installation failed or already installed")
    
    # Check GPU availability
    import torch
    if torch.cuda.is_available():
        print(f"🎮 GPU available: {torch.cuda.get_device_name(0)}")
        print(f"💾 GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("⚠️ No GPU available. Model will run on CPU (slower)")

# =============================================================================
# MEMORY OPTIMIZATION
# =============================================================================

def optimize_memory():
    """
    Optimize memory usage for Colab
    """
    import torch
    import gc
    
    print("🧹 Optimizing memory...")
    
    # Clear cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # Garbage collection
    gc.collect()
    
    # Memory info
    if torch.cuda.is_available():
        print(f"💾 GPU memory allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
        print(f"💾 GPU memory cached: {torch.cuda.memory_reserved() / 1e9:.2f} GB")

# =============================================================================
# EXAMPLE USAGE
# =============================================================================

def main():
    """
    Main function to deploy Llama in Colab
    """
    print("🦙 Llama-3.1-8B-Instruct Colab Deployment")
    print("=" * 50)
    
    # Setup environment
    setup_colab_environment()
    
    # Optimize memory
    optimize_memory()
    
    # Deploy model (choose one method)
    try:
        # Method 1: Transformers (Recommended)
        model, tokenizer = deploy_llama_transformers()
        
        # Interactive chat loop
        print("\n💬 Interactive Chat (type 'quit' to exit):")
        while True:
            user_input = input("\n👤 You: ")
            if user_input.lower() in ['quit', 'exit', 'q']:
                break
            
            response = generate_response(user_input)
            print(f"🤖 Llama: {response}")
            
    except Exception as e:
        print(f"❌ Deployment failed: {e}")
        print("💡 Try using a GPU runtime in Colab for better performance")

if __name__ == "__main__":
    main()
