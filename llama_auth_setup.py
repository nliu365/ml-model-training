#!/usr/bin/env python3
"""
Fix for Llama-3.1-8B-Instruct Gated Repository Access
"""

# =============================================================================
# METHOD 1: Hugging Face Authentication (Recommended)
# =============================================================================

def setup_huggingface_auth():
    """
    Set up Hugging Face authentication for gated models
    """
    from huggingface_hub import login, notebook_login
    import os
    
    print("🔐 Setting up Hugging Face authentication...")
    
    # Method 1: Using notebook_login (for Colab/Jupyter)
    try:
        print("📝 Please login to Hugging Face...")
        notebook_login()
        print("✅ Authentication successful!")
        return True
    except Exception as e:
        print(f"❌ Notebook login failed: {e}")
    
    # Method 2: Using environment variable
    hf_token = os.getenv('HUGGINGFACE_TOKEN')
    if hf_token:
        try:
            login(token=hf_token)
            print("✅ Authentication with environment token successful!")
            return True
        except Exception as e:
            print(f"❌ Environment token login failed: {e}")
    
    # Method 3: Manual token input
    print("\n💡 Alternative: Set your Hugging Face token manually")
    print("1. Go to https://huggingface.co/settings/tokens")
    print("2. Create a new token with 'Read' permissions")
    print("3. Copy the token and use it below")
    
    return False

# =============================================================================
# METHOD 2: Alternative Models (No Authentication Required)
# =============================================================================

def get_alternative_models():
    """
    Get list of alternative models that don't require authentication
    """
    alternatives = {
        "microsoft/DialoGPT-large": "Conversational AI model",
        "google/flan-t5-large": "Instruction-following model",
        "EleutherAI/gpt-j-6B": "Open source GPT model",
        "microsoft/DialoGPT-medium": "Smaller conversational model",
        "google/flan-t5-base": "Smaller instruction model",
        "facebook/blenderbot-400M-distill": "Conversational bot",
        "microsoft/DialoGPT-small": "Lightweight conversational model"
    }
    
    print("🔄 Alternative models (no authentication required):")
    for model, description in alternatives.items():
        print(f"  • {model}: {description}")
    
    return alternatives

# =============================================================================
# METHOD 3: Updated Llama Deployment with Authentication
# =============================================================================

def deploy_llama_with_auth():
    """
    Deploy Llama with proper authentication
    """
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from huggingface_hub import login
    import warnings
    warnings.filterwarnings("ignore")
    
    print("🦙 Deploying Llama-3.1-8B-Instruct with authentication...")
    
    # First, try to authenticate
    if not setup_huggingface_auth():
        print("❌ Authentication failed. Using alternative model...")
        return deploy_alternative_model()
    
    # Model configuration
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
            use_auth_token=True  # Add this parameter
        )
        
        print("📥 Loading model...")
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quantization_config,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.float16,
            use_auth_token=True  # Add this parameter
        )
        
        print("✅ Llama model loaded successfully!")
        return model, tokenizer
        
    except Exception as e:
        print(f"❌ Failed to load Llama model: {e}")
        print("🔄 Falling back to alternative model...")
        return deploy_alternative_model()

# =============================================================================
# METHOD 4: Alternative Model Deployment
# =============================================================================

def deploy_alternative_model():
    """
    Deploy an alternative model that doesn't require authentication
    """
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import warnings
    warnings.filterwarnings("ignore")
    
    print("🔄 Deploying alternative model...")
    
    # Use a model that doesn't require authentication
    model_name = "microsoft/DialoGPT-large"  # Good alternative for conversation
    
    try:
        print("📥 Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        print("📥 Loading model...")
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

# =============================================================================
# METHOD 5: Complete Colab Setup with Authentication
# =============================================================================

def colab_setup_with_auth():
    """
    Complete Colab setup that handles authentication
    """
    print("🚀 Complete Colab Setup for Llama (with authentication handling)")
    print("=" * 70)
    
    # Install required packages
    import subprocess
    import sys
    
    packages = [
        "torch",
        "transformers",
        "accelerate", 
        "bitsandbytes",
        "huggingface_hub",
        "sentencepiece",
        "protobuf"
    ]
    
    print("📦 Installing required packages...")
    for package in packages:
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", package], 
                         check=True, capture_output=True)
            print(f"✅ {package} installed")
        except subprocess.CalledProcessError:
            print(f"⚠️ {package} installation failed or already installed")
    
    # Try to load Llama with authentication
    model, tokenizer = deploy_llama_with_auth()
    
    if model is not None and tokenizer is not None:
        print("🎉 Model deployment successful!")
        return model, tokenizer
    else:
        print("❌ All deployment methods failed")
        return None, None

# =============================================================================
# METHOD 6: Manual Token Setup for Colab
# =============================================================================

def manual_token_setup():
    """
    Manual token setup instructions for Colab
    """
    print("""
🔐 MANUAL AUTHENTICATION SETUP FOR COLAB:

1. Go to https://huggingface.co/settings/tokens
2. Create a new token with 'Read' permissions
3. Copy the token
4. In Colab, run this cell:

```python
from huggingface_hub import login
login(token="YOUR_TOKEN_HERE")
```

5. Or set it as an environment variable:

```python
import os
os.environ['HUGGINGFACE_TOKEN'] = 'YOUR_TOKEN_HERE'
```

6. Then run the model loading code again.

ALTERNATIVE: Use a different model that doesn't require authentication:
- microsoft/DialoGPT-large
- google/flan-t5-large  
- EleutherAI/gpt-j-6B
""")

# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("🦙 Llama-3.1-8B-Instruct Authentication Fix")
    print("=" * 50)
    
    # Show authentication options
    manual_token_setup()
    
    # Show alternative models
    get_alternative_models()
    
    # Try to deploy with authentication
    model, tokenizer = deploy_llama_with_auth()
    
    if model and tokenizer:
        print("✅ Ready to use!")
    else:
        print("❌ Please follow the authentication steps above")
