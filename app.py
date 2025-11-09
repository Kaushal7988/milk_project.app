import streamlit as st
import cv2
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from PIL import Image
import os

# --- THIS IS THE FIX ---
# st.set_page_config() is now the FIRST Streamlit command.
st.set_page_config(page_title="MilkGuard AI", layout="centered")

# --- Configuration ---
# This is your "database" of RGB values
PREBUILT_DATA_PATH = "milk_data_prebuilt.csv" 
# This is the folder for your 3 demo images
REFERENCE_DIR = "reference_images"
# This defines how big of a square to crop from the center
CROP_SIZE = 50 

# --- 1. Helper Function: Extract RGB ---
@st.cache_data # Cache this function for speed
def get_average_rgb(image_bytes, crop_size=CROP_SIZE):
    """
    Takes image bytes (from an upload), crops the center 50x50 pixels,
    and returns the average (R, G, B) values.
    """
    try:
        # Read image from bytes using OpenCV
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        # Get dimensions and find the center
        h, w, _ = img.shape
        start_y = (h // 2) - (crop_size // 2)
        end_y = (h // 2) + (crop_size // 2)
        start_x = (w // 2) - (crop_size // 2)
        end_x = (w // 2) + (crop_size // 2)
        
        # Crop the center
        roi = img[start_y:end_y, start_x:end_x]

        # Calculate average color (OpenCV is BGR)
        avg_colors = cv2.mean(roi)
        
        # Convert BGR to RGB for the model
        avg_r = int(avg_colors[2])
        avg_g = int(avg_colors[1])
        avg_b = int(avg_colors[0])

        return (avg_r, avg_g, avg_b)
    
    except Exception as e:
        st.error(f"Error processing image: {e}")
        return None

# --- 2. Helper Function: Load Model ---
@st.cache_resource # Cache the trained model so it's only loaded once
def load_model():
    """
    Loads the "pre-built" data from the CSV file and trains a simple
    K-Nearest Neighbors (KNN) model. This model is very fast and
    perfect for finding the "closest match" in your data.
    """
    try:
        # Load the pre-built dataset from the CSV
        df = pd.read_csv(PREBUILT_DATA_PATH)
        
        # Define features (X) and target (y)
        features = ['R_avg', 'G_avg', 'B_avg']
        target = 'Quality'
        X = df[features]
        y = df[target]
        
        # Create and train the model
        # K=5 means it will find the 5 "closest" neighbors to vote
        model = KNeighborsClassifier(n_neighbors=5)
        model.fit(X, y)
        
        # Return the trained model and the dataframe
        return model, df 
        
    except FileNotFoundError:
        st.error(f"FATAL ERROR: '{PREBUILT_DATA_PATH}' not found.")
        st.error("Please create this file in the same folder as app.py")
        st.stop() # This command stops the script
    except Exception as e:
        st.error(f"Fatal Error loading model: {e}")
        st.stop() # This command stops the script

# --- 3. Load Resources ---
# This runs once when the app starts
model, df = load_model()

# --- 4. Main App Interface ---
st.title("🥛 MilkGuard AI")

# --- 5. "How This Works" (For Your Teacher) ---
with st.expander("🔬 Click Here to See How This Works"):
    st.info(
        "The app finds the closest match for your uploaded image's "
        "average RGB color from a pre-built dataset."
    )
    
    # Show your 3 reference images
    st.subheader("1. Visual Reference Samples")
    st.write("These are your 3 'gold standard' images.")
    col1, col2, col3 = st.columns(3)
    cols = {'good': col1, 'fair': col2, 'poor': col3}
    
    for quality in ['good', 'fair', 'poor']:
        path = os.path.join(REFERENCE_DIR, f"{quality}.jpg")
        if os.path.exists(path):
            with cols[quality]:
                st.caption(f"{quality.title()} (Your Photo)")
                img = Image.open(path)
                # --- FIX 2: Replaced use_column_width ---
                st.image(img, use_container_width=True)
        else:
            with cols[quality]:
                st.error(f"Missing '{quality}.jpg' in 'reference_images' folder.")
    
    # Show the "pre-built" dataset
    st.subheader("2. Pre-built Data (The AI's 'Brain')")
    st.write(f"The AI was trained on {len(df)} samples (showing first 10):")
    st.dataframe(df.head(10))

# --- 6. "Try It Yourself" (The Predictor) ---
st.header("Test Your New Sample")
st.markdown("Upload your 25-minute MBRT photo to get a prediction.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Read and display the uploaded image
    image_bytes = uploaded_file.getvalue()
    # --- FIX 2: Replaced use_column_width ---
    st.image(image_bytes, caption='Your Uploaded Sample', use_container_width=True)
    
    # Show a loading spinner
    with st.spinner('Analyzing color...'):
        
        # 1. Extract RGB values from the uploaded image
        user_rgb = get_average_rgb(image_bytes)
        
        if user_rgb:
            st.write(f"**Extracted RGB:** R: {user_rgb[0]}, G: {user_rgb[1]}, B: {user_rgb[2]}")
            
            # 2. Format data for the model (needs to be a 2D array)
            #    *** --- FIX 1: The TYPO IS FIXED HERE --- ***
            model_input = [user_rgb] # e.g., [[100, 120, 170]]
            
            # 3. Make prediction
            try:
                # model.predict finds the single best class
                prediction = model.predict(model_input)
                # model.predict_proba finds the confidence
                probability = model.predict_proba(model_input)
                
                predicted_label = prediction[0]
                confidence = np.max(probability) * 100
                
                # 4. Show the final result
                st.subheader("Prediction Result:")
                if predicted_label == 'poor':
                    st.error(f"**Quality: {predicted_label.title()}** (Confidence: {confidence:.1f}%)")
                elif predicted_label == 'fair':
                    st.warning(f"**Quality: {predicted_label.title()}** (Confidence: {confidence:.1f}%)")
                else: # 'good'
                    st.success(f"**Quality: {predicted_label.title()}** (Confidence: {confidence:.1f}%)")
            
            except Exception as e:
                st.error(f"Error during prediction: {e}")
                