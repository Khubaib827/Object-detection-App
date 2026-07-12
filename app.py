import streamlit as st
import cv2
import numpy as np
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from detector import ObjectDetector

st.set_page_config(page_title="Object Detection", page_icon="🚀", layout="wide")

st.markdown("""
    <h1 style='text-align:center;color:#00FF00;'>🚀 Object Detection App</h1>
    <p style='text-align:center;'>Upload images or use webcam capture</p>
""", unsafe_allow_html=True)

@st.cache_resource
def load_detector():
    return ObjectDetector()

try:
    detector = load_detector()
    st.success("✅ Model Loaded Successfully!")
except Exception as e:
    st.error(f"❌ Error loading model: {e}")
    st.stop()

with st.sidebar:
    st.markdown("## ⚙️ Settings")
    confidence = st.slider("Confidence Threshold", 0.1, 0.9, 0.5, 0.05)
    detector.confidence = confidence
    
    st.markdown("---")
    st.markdown("""
    **Model:** YOLOv8  
    **Classes:** 80 Objects  
    **Input:** Image Upload
    """)

# Tabs
tab1, tab2 = st.tabs(["📷 Webcam Capture", "📤 Upload Image"])

# Tab 1: Webcam
with tab1:
    st.markdown("### 📷 Webcam Capture")
    
    camera_image = st.camera_input("Take a photo with your webcam")
    
    if camera_image is not None:
        bytes_data = camera_image.getvalue()
        np_arr = np.frombuffer(bytes_data, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        
        result = detector.detect(img)
        annotated = detector.draw_detections(img, result['detections'])
        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### Original")
            original_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            st.image(original_rgb, channels="RGB", width=400)
        with col2:
            st.markdown("#### Annotated")
            st.image(annotated_rgb, channels="RGB", width=400)
        
        st.markdown("### 📊 Results")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("🎯 Total Objects", result['total'])
        with col2:
            st.metric("🏷️ Unique Classes", len(result['counts']))
        with col3:
            st.metric("📸 Image Size", f"{img.shape[1]}x{img.shape[0]}")
        
        if result['counts']:
            st.write("**Detected Objects:**")
            for label, count in result['counts'].items():
                st.write(f"- **{label}**: {count}")

# Tab 2: Upload Image
with tab2:
    st.markdown("### 📤 Upload Image for Detection")
    
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        
        result = detector.detect(image)
        annotated = detector.draw_detections(image, result['detections'])
        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### Original")
            original_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            st.image(original_rgb, channels="RGB", width=400)
        with col2:
            st.markdown("#### Annotated")
            st.image(annotated_rgb, channels="RGB", width=400)
        
        st.markdown("### 📊 Results")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("🎯 Total Objects", result['total'])
        with col2:
            st.metric("🏷️ Unique Classes", len(result['counts']))
        with col3:
            st.metric("📸 Image Size", f"{image.shape[1]}x{image.shape[0]}")
        
        if result['counts']:
            st.write("**Detected Objects:**")
            for label, count in result['counts'].items():
                st.write(f"- **{label}**: {count}")

st.markdown("---")
st.markdown("<p style='text-align:center;color:#666;'>🚀 Built with Streamlit & YOLOv8 | 80 Object Classes</p>", unsafe_allow_html=True)