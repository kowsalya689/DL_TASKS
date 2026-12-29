import streamlit as st
from PIL import Image

from palette import extract, recolour, sample_image, text_colour, to_hex

st.set_page_config(page_title="Colour Palette Extractor", page_icon="🎨")

st.title("🎨 Colour Palette Extractor")
st.write("Upload a picture and K-means clustering finds its main colours. "
         "Use the palette for design, a website theme or a presentation.")

upload = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg", "webp"])
k = st.slider("Number of colours", 2, 10, 5)

try:
    image = Image.open(upload) if upload is not None else sample_image()
    image.load()
except Exception:
    st.error("That file could not be read as an image. Please try a PNG or JPEG.")
    st.stop()
if upload is None:
    st.info("Showing a sample picture. Upload your own to try it.")

palette = extract(image, k)
if len(palette) < k:
    st.caption(f"This image only has {len(palette)} different colours, so that is all that was found.")

col1, col2 = st.columns(2)
col1.image(image, caption="Original", use_container_width=True)
col2.image(recolour(image, palette), caption=f"Repainted with only {len(palette)} colours", use_container_width=True)

st.subheader("Palette")
bar = "".join(
    f'<div style="flex:{max(share, 0.04)};background:{to_hex(rgb)};color:{text_colour(rgb)};'
    f'padding:28px 4px;text-align:center;font:600 13px monospace">{to_hex(rgb)}<br>{share:.0%}</div>'
    for rgb, share in palette
)
st.markdown(f'<div style="display:flex;border-radius:8px;overflow:hidden">{bar}</div>', unsafe_allow_html=True)

st.dataframe(
    [{"Colour": to_hex(rgb), "RGB": f"{rgb[0]}, {rgb[1]}, {rgb[2]}", "Share of image": f"{share:.1%}"}
     for rgb, share in palette],
    hide_index=True,
)
st.caption("Each width is that colour's share of the picture (narrow shares are widened a little so they stay readable). "
           "The image is shrunk to 150 pixels first, which is fast and keeps the colours. A learning project.")
