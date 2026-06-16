import streamlit as st
from ultralytics import YOLO
from PIL import Image

# ======================
# Page Config
# ======================
st.set_page_config(
    page_title="Bangla Sign Language Translator",
    page_icon="🤟",
    layout="wide"
)

# ======================
# Custom CSS
# ======================
st.markdown("""
<style>

.main{
background-color:#0f172a;
}

h1{
color:white;
}

h2,h3{
color:white;
}

div[data-testid="metric-container"]{
background-color:#1e293b;
padding:20px;
border-radius:15px;
box-shadow:0px 0px 15px rgba(0,255,255,0.2);
}

.stAlert{
border-radius:15px;
}

.block-container{
padding-top:1rem;
padding-bottom:1rem;
}

</style>
""", unsafe_allow_html=True)

# ======================
# Header
# ======================
st.markdown("""
<h1 style='text-align:center;color:#06b6d4;'>
🤟 Bangla Sign Language Translator
</h1>

<h4 style='text-align:center;color:white;'>
AI Powered by YOLOv8
</h4>
""", unsafe_allow_html=True)

st.divider()

# ======================
# Load Model
# ======================
model = YOLO("best.pt")

# ======================
# Sidebar
# ======================
with st.sidebar:

    st.title("⚙️ Settings")

    st.info("""
Upload an image containing Bangla Sign Language and let YOLOv8 recognize it.
""")

    st.success("Model: YOLOv8")

# ======================
# Upload Image
# ======================
uploaded_file = st.file_uploader(
    "📤 Upload Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:

    image = Image.open(uploaded_file)

    # Prediction
    results = model(image)

    annotated_frame = results[0].plot()

    # Get class and confidence
    if len(results[0].boxes) > 0:

        class_id = int(results[0].boxes.cls[0])
        confidence = float(results[0].boxes.conf[0])

        label = model.names[class_id]

    else:

        label = "No Sign"
        confidence = 0

    # ======================
    # Image Section
    # ======================
    col1, col2 = st.columns(2)

    with col1:

        st.subheader("📷 Original Image")

        st.image(
            image,
            use_container_width=True
        )

    with col2:

        st.subheader("🎯 Detection Result")

        st.image(
            annotated_frame,
            use_container_width=True
        )

    st.divider()

    # ======================
    # Metrics
    # ======================
    m1, m2, m3 = st.columns(3)

    with m1:
        st.metric(
            "Detected Sign",
            label
        )

    with m2:
        st.metric(
            "Confidence",
            f"{confidence*100:.2f}%"
        )

    with m3:
        st.metric(
            "Objects",
            len(results[0].boxes)
        )

    st.divider()

    # ======================
    # Prediction Card
    # ======================
    st.success(
        f"✅ Predicted Sign: {label}"
    )

    st.progress(confidence)

else:

    st.info("👆 Upload an image to begin detection.")

# ======================
# Footer
# ======================
st.divider()

st.markdown(
"""
<center>

### 🤟 Bangla Sign Language Translator

Made with ❤️ using Streamlit and YOLOv8

</center>
""",
unsafe_allow_html=True
)