import streamlit as st
from PIL import Image
import numpy as np
import cv2

# -------------------------------
# APP CONFIG
# -------------------------------
st.set_page_config(page_title="Matrix Image Processing", page_icon="🧮", layout="wide")

# -------------------------------
# SIDEBAR NAVIGATION
# -------------------------------
menu = st.sidebar.radio(
    "📌 Menu",
    ["Home", "Image Tools", "Team"]
)

# =======================================================
# 1. HOME PAGE
# =======================================================
if menu == "Home":
    st.title("✨ Welcome to Matrix Transformation App")

    st.write("""
Aplikasi ini menunjukkan bagaimana **matriks digunakan untuk mentransformasi gambar** 
dalam pengolahan citra digital. Semua efek yang kamu terapkan di menu *Image Tools* 
dihitung menggunakan operasi **matriks 2×3**.
""")

    st.subheader("🔷 Apa yang dilakukan aplikasi ini?")
    
    col1, col2 = st.columns(2)

    with col1:
        st.write("""
Menggunakan operasi matriks, kamu bisa melakukan:

- ✨ **Translation** — Geser Gambar  
- ✨ **Scaling** — Perbesar / Perkecil  
- ✨ **Rotation** — Putar Gambar  
- ✨ **Shearing** — Buat Gambar Miring  
- ✨ **Reflection** — Cermin Gambar  
- ✨ **Filtering** — Blur & Sharpen  
""")

    with col2:
        st.image(
            "https://upload.wikimedia.org/wikipedia/commons/thumb/2/2b/2D_affine_transformation_matrix.svg/320px-2D_affine_transformation_matrix.svg.png",
            caption="Matrix Transformation Concept",
            use_column_width=True
        )

    st.subheader("🔹 Kenapa harus Matriks?")  
    st.info("""
Karena transformasi gambar adalah **perhitungan koordinat**.  
Setiap pixel dihitung ulang berdasarkan perkalian matriks.  
**Tanpa matriks → tidak ada transformasi.**
""")

    st.success("➡ Silakan buka menu *Image Tools* untuk mencoba langsung 🚀")

# =======================================================
# 2. IMAGE TOOLS PAGE
# =======================================================
elif menu == "Image Tools":

    st.title("🖼️ Geometric Transformations (Matrix-Based)")

    st.markdown("""
This page shows *geometric transformations* using *2D matrices*.

### Affine Transformation Matrix (2×3)
""")

    st.latex(r"""
M =
\begin{bmatrix}
a_{11} & a_{12} & t_x \\
a_{21} & a_{22} & t_y
\end{bmatrix}
""")

    st.markdown("### Applied using:")

    st.latex(r"""
\begin{bmatrix}
x' \\
y'
\end{bmatrix}
=
M
\cdot
\begin{bmatrix}
x \\
y \\
1
\end{bmatrix}
""")

    # Upload image
    uploaded_file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])

    if uploaded_file is None:
        st.warning("Please upload an image to begin.")
        st.stop()

    # Load to array
    image = Image.open(uploaded_file).convert("RGB")
    img_array = np.array(image)
    rows, cols = img_array.shape[:2]

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(image, use_column_width=True)

    st.sidebar.header("Transformation Controls")

    transform_type = st.sidebar.selectbox(
        "Choose a geometric transformation",
        ["Translation", "Scaling", "Rotation", "Shearing", "Reflection"]
    )

    M = None
    transformed = img_array.copy()

    # Translation
    if transform_type == "Translation":
        st.sidebar.markdown("### Translation parameters")
        tx = st.sidebar.slider("Translate X", -cols, cols, 0, step=10)
        ty = st.sidebar.slider("Translate Y", -rows, rows, 0, step=10)

        M = np.float32([[1, 0, tx],
                        [0, 1, ty]])
        transformed = cv2.warpAffine(img_array, M, (cols, rows))

    # Scaling
    elif transform_type == "Scaling":
        st.sidebar.markdown("### Scaling parameters")
        sx = st.sidebar.slider("Scale X", 0.1, 3.0, 1.0, step=0.1)
        sy = st.sidebar.slider("Scale Y", 0.1, 3.0, 1.0, step=0.1)

        M = np.float32([[sx, 0, 0],
                        [0, sy, 0]])

        new_cols = int(cols * sx)
        new_rows = int(rows * sy)

        transformed = cv2.warpAffine(img_array, M, (new_cols, new_rows))

    # Rotation
    elif transform_type == "Rotation":
        st.sidebar.markdown("### Rotation parameters")
        angle = st.sidebar.slider("Angle", -180, 180, 0, step=5)
        scale = st.sidebar.slider("Uniform scale", 0.1, 3.0, 1.0)

        center = (cols / 2, rows / 2)
        M = cv2.getRotationMatrix2D(center, angle, scale)

        transformed = cv2.warpAffine(img_array, M, (cols, rows))

    # Shearing
    elif transform_type == "Shearing":
        st.sidebar.markdown("### Shearing parameters")
        shear_axis = st.sidebar.radio("Shear Direction", ["X-axis", "Y-axis"])
        sh = st.sidebar.slider("Shear factor", -1.0, 1.0, 0.0)

        if shear_axis == "X-axis":
            M = np.float32([[1, sh, 0],
                            [0, 1, 0]])
            new_cols = int(cols + abs(sh) * rows)
            transformed = cv2.warpAffine(img_array, M, (new_cols, rows))

        else:
            M = np.float32([[1, 0, 0],
                            [sh, 1, 0]])
            new_rows = int(rows + abs(sh) * cols)
            transformed = cv2.warpAffine(img_array, M, (cols, new_rows))

    # Reflection
    elif transform_type == "Reflection":
        st.sidebar.markdown("### Reflection parameters")
        axis = st.sidebar.radio("Reflection axis", ["Vertical", "Horizontal"])

        if axis == "Vertical":
            M = np.float32([[-1, 0, cols],
                            [0, 1, 0]])
            transformed = cv2.warpAffine(img_array, M, (cols, rows))

        else:
            M = np.float32([[1, 0, 0],
                            [0, -1, rows]])
            transformed = cv2.warpAffine(img_array, M, (cols, rows))

    # SHOW RESULT
    with col2:
        st.subheader("Transformed Image")
        st.image(transformed, use_column_width=True)

    # SHOW MATRIX
    st.markdown("---")
    st.subheader("Transformation Matrix (2×3)")

    if M is not None:
        st.write(M)
    else:
        st.info("No transformation matrix yet.")

# =======================================================
# 3. TEAM PAGE
# =======================================================
elif menu == "Team":
    st.title("👥 Our Team — Kelompok 2")

    col1, col2, col3, col4 = st.columns(4)

    def card(name, nim, photo):
        st.markdown(f"""
        <div style='background:white; padding:12px; border-radius:12px; 
        box-shadow:2px 2px 10px rgba(0,0,0,0.1); text-align:center'>
            <img src='{photo}' width='140' style='border-radius:10px; margin-bottom:8px;'>
            <h4 style='margin:0; color:#a53661'>{name}</h4>
            <p style='margin:0; color:#444'>{nim}</p>
        </div>
        """, unsafe_allow_html=True)

    with col1: card("Andi Nur Alifah", "004202400019", "https://i.imgur.com/Zu1uZ1K.jpg")
    with col2: card("Nolita Salsabila", "004202400105", "https://i.imgur.com/Zu1uZ1K.jpg")
    with col3: card("Selviana Fitri", "004202400029", "https://i.imgur.com/Zu1uZ1K.jpg")
    with col4: card("Tiara Luthfi Maharani", "004202400126", "https://i.imgur.com/Zu1uZ1K.jpg")
