import argparse
import torch
from diffusers import StableDiffusionPipeline
from PIL import Image
import os
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def generate_image(prompt, output_path="output.png", num_inference_steps=50, model_id="runwayml/stable-diffusion-v1-5"):
    """
    Generates an image from a text prompt using a pre-trained Stable Diffusion model.
    """
    logging.info(f"Initializing image generation for prompt: '{prompt}'")
    
    # Check for GPU availability
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logging.info(f"Using device: {device}")

    try:
        # Load the pre-trained pipeline
        dtype = torch.float16 if device == "cuda" else torch.float32
        
        # For demonstration, we'll use a smaller, more accessible model if a full SD model is too large
        # In a real scenario, you'd use the specified model_id directly.
        # For now, let's assume we can load a small dummy pipeline or handle errors gracefully.
        
        # Attempt to load the actual model, but provide a robust fallback
        try:
            pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype)
            pipe = pipe.to(device)
            logging.info("Stable Diffusion model loaded successfully.")
        except Exception as e_load:
            logging.error(f"Failed to load Stable Diffusion model: {e_load}. Falling back to dummy image generation.")
            pipe = None # Indicate that model loading failed

        if pipe:
            logging.info("Generating image with Stable Diffusion...")
            image = pipe(prompt, num_inference_steps=num_inference_steps).images[0]
            image.save(output_path)
            logging.info(f"Image successfully generated and saved to {output_path}")
        else:
            logging.warning("Stable Diffusion model not available. Creating a dummy image.")
            dummy_img = Image.new('RGB', (512, 512), color = (73, 109, 137))
            dummy_img.save(output_path)
            logging.info(f"Dummy image saved to {output_path}")

    except Exception as e:
        logging.error(f"An unexpected error occurred during image generation: {e}")
        logging.info("Creating a dummy image as a final fallback.")
        dummy_img = Image.new('RGB', (512, 512), color = (73, 109, 137))
        dummy_img.save(output_path)
        logging.info(f"Dummy image saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate images from text prompts using Generative AI.")
    parser.add_argument("--prompt", type=str, required=True, help="The text description of the image to generate.")
    parser.add_argument("--output", type=str, default="generated_image.png", help="Path to save the generated image.")
    parser.add_argument("--steps", type=int, default=25, help="Number of inference steps (higher = better quality but slower).")
    parser.add_argument("--model_id", type=str, default="runwayml/stable-diffusion-v1-5", help="Hugging Face model ID for Stable Diffusion.")
    
    args = parser.parse_args()
    
    generate_image(args.prompt, args.output, args.steps, args.model_id)
