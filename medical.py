import os
from PIL import Image as PILImage
from agno.agent import Agent
from agno.models.google import Gemini
from agno.tools.duckduckgo import DuckDuckGoTools
from agno.media import Image as AgnoImage
import streamlit as st
import time

# Set your API Key (Replace with your actual key)
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY", "AIzaSyB2wLJ2G-lB17TQzk5s0Iy3_thjm87lnA4")
os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY

# Ensure API Key is provided
if not GOOGLE_API_KEY or GOOGLE_API_KEY == "AIzaSyB2wLJ2G-lB17TQzk5s0Iy3_thjm87lnA4":
    st.warning("⚠️ Please set your Google API Key in the GOOGLE_API_KEY environment variable for better security")

# Initialize the Medical Agent with error handling
try:
    medical_agent = Agent(
        model=Gemini(id="gemini-1.5-flash"),  # Changed to a more stable model
        tools=[DuckDuckGoTools()],
        markdown=True
    )
except Exception as e:
    st.error(f"Failed to initialize medical agent: {e}")
    st.stop()

# Medical Analysis Query
query = """
You are a highly skilled medical imaging expert with extensive knowledge in radiology and diagnostic imaging. Analyze the medical image and structure your response as follows:

### 1. Image Type & Region
- Identify imaging modality (X-ray/MRI/CT/Ultrasound/etc.).
- Specify anatomical region and positioning.
- Evaluate image quality and technical adequacy.

### 2. Key Findings
- Highlight primary observations systematically.
- Identify potential abnormalities with detailed descriptions.
- Include measurements and densities where relevant.

### 3. Diagnostic Assessment
- Provide primary diagnosis with confidence level.
- List differential diagnoses ranked by likelihood.
- Support each diagnosis with observed evidence.
- Highlight critical/urgent findings.

### 4. Patient-Friendly Explanation
- Simplify findings in clear, non-technical language.
- Avoid medical jargon or provide easy definitions.
- Include relatable visual analogies.

### 5. Research Context
- Use DuckDuckGo search to find recent medical literature.
- Search for standard treatment protocols.
- Provide 2-3 key references supporting the analysis.

Ensure a structured and medically accurate response using clear markdown formatting.
"""

# Function to analyze medical image
def analyze_medical_image(image_path):
    """Processes and analyzes a medical image using AI."""
    
    temp_path = None  # Initialize temp_path
    try:
        # Open and resize image
        image = PILImage.open(image_path)
        width, height = image.size
        aspect_ratio = width / height
        new_width = 500
        new_height = int(new_width / aspect_ratio)
        resized_image = image.resize((new_width, new_height))

        # Save resized image
        temp_path = "temp_resized_image.png"
        resized_image.save(temp_path)

        # Create AgnoImage object
        agno_image = AgnoImage(filepath=temp_path)

        # Run AI analysis with retry logic for rate limiting
        max_retries = 3
        retry_delay = 5  # seconds
        
        for attempt in range(max_retries):
            try:
                response = medical_agent.run(query, images=[agno_image])
                return response.content
            except Exception as e:
                error_str = str(e)
                # Check if it's a rate limit error
                if "429" in error_str or "Too Many Requests" in error_str:
                    if attempt < max_retries - 1:  # Not the last attempt
                        time.sleep(retry_delay * (attempt + 1))  # Exponential backoff
                        continue
                # If not a rate limit error or all retries exhausted, re-raise
                raise e
                
    except Exception as e:
        error_str = str(e)
        if "429" in error_str or "Too Many Requests" in error_str:
            return "⚠️ Rate limit exceeded (429 Too Many Requests). Please wait a few minutes before trying again, or consider using your own Google API key for higher rate limits."
        return f"⚠️ Analysis error: {error_str}"
    finally:
        # Clean up temporary file if it exists and was created
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except:
                pass

# Streamlit UI setup
st.set_page_config(page_title="Medical Image Analysis", layout="centered")
st.title("🩺 Medical Image Analysis Tool 🔬")
st.markdown(
    """
    Welcome to the **Medical Image Analysis** tool! 📸
    Upload a medical image (X-ray, MRI, CT, Ultrasound, etc.), and our AI-powered system will analyze it, providing detailed findings, diagnosis, and research insights.
    Let's get started!
    """
)

# API Key input in sidebar
st.sidebar.header("Configuration:")
user_api_key = st.sidebar.text_input("Google API Key", type="password", value=GOOGLE_API_KEY if GOOGLE_API_KEY != "AIzaSyB2wLJ2G-lB17TQzk5s0Iy3_thjm87lnA4" else "")
if user_api_key:
    os.environ["GOOGLE_API_KEY"] = user_api_key
    GOOGLE_API_KEY = user_api_key

# Upload image section
st.sidebar.header("Upload Your Medical Image:")
uploaded_file = st.sidebar.file_uploader("Choose a medical image file", type=["jpg", "jpeg", "png", "bmp", "gif"])

# Button to trigger analysis
if uploaded_file is not None:
    # Display the uploaded image in Streamlit
    st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)
    
    if st.sidebar.button("Analyze Image"):
        with st.spinner("🔍 Analyzing the image... Please wait."):
            # Save the uploaded image to a temporary file
            file_extension = uploaded_file.name.split('.')[-1] if '.' in uploaded_file.name else 'jpg'
            image_path = f"temp_image.{file_extension}"
            with open(image_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            # Run analysis on the uploaded image
            try:
                report = analyze_medical_image(image_path)
                
                # Display the report
                st.subheader("📋 Analysis Report")
                st.markdown(report, unsafe_allow_html=True)
            except Exception as e:
                st.error(f"Analysis failed: {str(e)}")
            finally:
                # Clean up the saved image file
                if os.path.exists(image_path):
                    try:
                        os.remove(image_path)
                    except:
                        pass
else:
    st.warning("⚠️ Please upload a medical image to begin analysis.")