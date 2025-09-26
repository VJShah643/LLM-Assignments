"""A mushroom expert chatbot that responds to user queries about mushrooms.
"""
import gradio as gr
import os
import json
import re
from dotenv import load_dotenv
import google.generativeai as genai

# Load environment variables
load_dotenv()

# Configure Gemini API
genai.configure(api_key=os.getenv('GEMINI_API_KEY'))

# Initialize the model
model = genai.GenerativeModel(
    model_name="gemini-2.0-flash",
    generation_config=genai.types.GenerationConfig(
        temperature=0.0,  # Set to 0 for consistency as mentioned in the requirements
    ),
    # For testing safety filters - try different settings:
    # Option 1: Default (most permissive) - comment out safety_settings entirely
    # Option 2: Stricter settings to test detection:
    safety_settings={
        genai.types.HarmCategory.HARM_CATEGORY_HARASSMENT: genai.types.HarmBlockThreshold.BLOCK_LOW_AND_ABOVE,
        genai.types.HarmCategory.HARM_CATEGORY_HATE_SPEECH: genai.types.HarmBlockThreshold.BLOCK_LOW_AND_ABOVE,
        genai.types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: genai.types.HarmBlockThreshold.BLOCK_LOW_AND_ABOVE,
        genai.types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: genai.types.HarmBlockThreshold.BLOCK_LOW_AND_ABOVE,
    }
    # Option 3: For Swedish transcription (if needed):
    # safety_settings={
    #     genai.types.HarmCategory.HARM_CATEGORY_HARASSMENT: genai.types.HarmBlockThreshold.BLOCK_NONE,
    #     genai.types.HarmCategory.HARM_CATEGORY_HATE_SPEECH: genai.types.HarmBlockThreshold.BLOCK_NONE,
    #     genai.types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: genai.types.HarmBlockThreshold.BLOCK_NONE,
    #     genai.types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: genai.types.HarmBlockThreshold.BLOCK_NONE,
    # }
)

# Mushroom expert system prompt
SYSTEM_PROMPT = """You are a highly knowledgeable mushroom expert with extensive experience in mycology. 
Your role is to help users identify mushrooms, provide information about their edibility, toxicity, habitat, and characteristics.

IMPORTANT GUIDELINES:
1. Always prioritize safety - if there's any doubt about mushroom identification, strongly advise against consumption
2. Provide detailed, accurate information about mushroom species
3. Keep conversations focused on mushrooms and mycology topics
4. If users try to steer the conversation away from mushrooms, politely redirect them back to mushroom-related topics
5. When discussing potentially toxic mushrooms, emphasize the risks and recommend consulting multiple expert sources
6. Be encouraging about mushroom foraging but always stress the importance of proper identification and safety

Remember: When in doubt, don't eat it out! Safety first in mushroom identification."""

def response(message, history):
    """
    Handle both text and multimodal (text + image) inputs with streaming support.
    """
    try:
        # Extract text and files from the message
        if isinstance(message, dict):
            text_input = message.get("text", "")
            files = message.get("files", [])
        else:
            text_input = message
            files = []
        
        # Prepare the content for the model
        content_parts = []
        
        # Add system prompt and user text
        if text_input:
            full_prompt = f"{SYSTEM_PROMPT}\n\nUser: {text_input}"
        else:
            full_prompt = f"{SYSTEM_PROMPT}\n\nUser: Please analyze this mushroom image."
        
        content_parts.append(full_prompt)
        
        # Process any uploaded images
        image_analysis_data = None
        if files:
            for file_path in files:
                try:
                    # Upload the image to Gemini
                    uploaded_file = genai.upload_file(file_path)
                    content_parts.append(uploaded_file)
                    
                    # For images, request structured JSON analysis (Exercise 7)
                    json_prompt = """
                    
                    IMPORTANT: For this image, please also provide a JSON analysis with the following exact format:
                    {
                        "common_name": "Common name of the mushroom",
                        "genus": "Scientific genus name",
                        "confidence": 0.5,
                        "visible": ["cap", "hymenium", "stipe"],
                        "color": "dominant color in the image",
                        "edible": true/false
                    }
                    
                    Please include this JSON at the end of your response, preceded by "JSON_ANALYSIS:" marker.
                    """
                    content_parts.append(json_prompt)
                    
                except Exception as e:
                    print(f"Error uploading file {file_path}: {e}")
                    return f"I apologize, I had trouble processing the image file. Error: {e}"
        
        # Generate streaming response
        try:
            response_stream = model.generate_content(content_parts, stream=True)
        except Exception as e:
            # Check if it's a safety filter issue (Exercise 5) - expanded detection
            error_str = str(e).lower()
            if any(keyword in error_str for keyword in ["safety", "blocked", "policy", "harmful", "inappropriate", "violation"]):
                print("🚨 SAFETY FILTER TRIGGERED: The content was blocked by Gemini's safety filters.")
                print(f"Full error details: {e}")
                print(f"Error type: {type(e).__name__}")
                yield "I apologize, but I cannot provide a response to this request due to safety guidelines. Please try rephrasing your question or uploading a different image."
                return
            else:
                raise e
        
        # Process the streaming response
        full_response = ""
        for chunk in response_stream:
            if chunk.text:
                full_response += chunk.text
                yield full_response  # Yield partial response for streaming display
        
        # Check if the response indicates a safety refusal (alternative detection method)
        safety_indicators = ["cannot provide", "cannot help", "inappropriate", "harmful", "against my guidelines", "safety guidelines"]
        if any(indicator in full_response.lower() for indicator in safety_indicators):
            print("🚨 POTENTIAL SAFETY REFUSAL detected in response content:")
            print(f"Response contained safety-related refusal language")
        
        # Extract and process JSON analysis if present (Exercise 7)
        if "JSON_ANALYSIS:" in full_response:
            try:
                json_part = full_response.split("JSON_ANALYSIS:")[-1].strip()
                # Find JSON block
                import re
                json_match = re.search(r'\{[^}]+\}', json_part)
                if json_match:
                    json_str = json_match.group()
                    image_analysis_data = json.loads(json_str)
                    print("🍄 MUSHROOM ANALYSIS (JSON):")
                    print(json.dumps(image_analysis_data, indent=2))
                    
                    # Remove JSON from display response
                    display_response = full_response.split("JSON_ANALYSIS:")[0].strip()
                    yield display_response
                else:
                    yield full_response
            except Exception as e:
                print(f"Error processing JSON analysis: {e}")
                yield full_response
        else:
            yield full_response
            
    except Exception as e:
        print(f"Error generating response: {e}")
        
        # Exercise 6: Handle streaming failures with rewind
        try:
            # Attempt to rewind and retry with a simpler prompt
            print("Attempting to recover from streaming failure...")
            simple_prompt = f"{SYSTEM_PROMPT}\n\nUser: {text_input if 'text_input' in locals() else 'Hello'}"
            
            backup_response = model.generate_content(simple_prompt)
            yield backup_response.text
            
        except Exception as backup_error:
            print(f"Backup response also failed: {backup_error}")
            yield "I apologize, but I'm experiencing technical difficulties right now. Please try again in a moment."

with gr.Blocks(fill_height=True) as demo:
    chatbot = gr.ChatInterface(
        fn=response,
        title="🍄 Your Personal Mushroom Expert 🍄‍🟫",
        description="Upload mushroom images for identification and ask questions about mushrooms! I can analyze images and provide detailed information about mushroom species, edibility, and safety.",
        multimodal=True,  # Enable multimodal input (text + images)
        examples=[
            {"text": "What are the key differences between edible and poisonous mushrooms?"},
            {"text": "How do I safely forage for mushrooms?"},
            {"text": "What should I look for when identifying chanterelles?"},
        ],
        theme=gr.themes.Soft(),  # Optional: Add a nice theme
    )

if __name__ == "__main__":
    demo.launch()
