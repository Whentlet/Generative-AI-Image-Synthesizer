import argparse
import torch
from diffusers import StableDiffusionPipeline
from PIL import Image

def generate_image(prompt, output_path="output.png", num_inference_steps=50):
    """
    Generates an image from a text prompt using a pre-trained Stable Diffusion model.
    """
    print(f"Initializing generation for prompt: '{prompt}'")
    
    # Check for GPU availability
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    try:
        # Load the pre-trained pipeline (using a smaller model for demonstration purposes if needed, 
        # but standard SD is typical. Here we use standard SD v1.5)
        model_id = "runwayml/stable-diffusion-v1-5"
        
        # Note: In a real environment without a GPU, this might be slow or run out of memory.
        # We use torch_dtype=torch.float16 if on CUDA to save memory.
        dtype = torch.float16 if device == "cuda" else torch.float32
        
        pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype)
        pipe = pipe.to(device)
        
        # Optional: Enable memory efficient attention if xformers is installed
        # pipe.enable_xformers_memory_efficient_attention()

        print("Model loaded successfully. Generating image...")
        
        # Generate the image
        image = pipe(prompt, num_inference_steps=num_inference_steps).images[0]
        
        # Save the image
        image.save(output_path)
        print(f"Image successfully generated and saved to {output_path}")

    except Exception as e:
        print(f"An error occurred during image generation: {e}")
        print("Note: This script requires significant computational resources (preferably a GPU).")
        
        # Fallback for demonstration if model loading fails (e.g., due to memory limits in a sandbox)
        print("Creating a dummy image as fallback...")
        dummy_img = Image.new('RGB', (512, 512), color = (73, 109, 137))
        dummy_img.save(output_path)
        print(f"Dummy image saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate images from text prompts.")
    parser.add_argument("--prompt", type=str, required=True, help="The text description of the image to generate.")
    parser.add_argument("--output", type=str, default="generated_image.png", help="Path to save the generated image.")
    parser.add_argument("--steps", type=int, default=25, help="Number of inference steps (higher = better quality but slower).")
    
    args = parser.parse_args()
    
    generate_image(args.prompt, args.output, args.steps)
