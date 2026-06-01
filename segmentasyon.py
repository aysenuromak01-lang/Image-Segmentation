import streamlit as st
import cv2
import numpy as np
from PIL import Image

st.set_page_config(page_title="Görüntü Bölütleme", page_icon="🖼️", layout="centered")

st.title("🖼️ Yapay Zeka ile Görüntü Bölütleme (Image Segmentation)")
st.write("Bir görsel yükleyin; sistem pikselleri analiz ederek nesne ve arka plan maskesini (Pixel-wise Mask) çıkarsın.")

# 1. Kullanıcıdan Resim Yüklemesini İsteme
uploaded_file = st.file_uploader("Lütfen bir resim seçin (JPG, JPEG, PNG)...", type=["jpg", "jpeg", "png"])

# Kullanıcıya kaydırıcı (Slider) ile dinamik eşik hassasiyeti sunma
threshold_val = st.slider("Bölütleme Hassasiyeti (Eşik Değeri):", min_value=10, max_value=240, value=127)

if uploaded_file is not None:
    # Resim verisini yükleme ve format dönüştürme
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # 2. Makaledeki Standart Boyuta (128x128) Dönüştürme
    img_resized = cv2.resize(img_rgb, (128, 128))
    
    if st.button("Piksel Maskesini Hesapla"):
        with st.spinner("Pikseller analiz ediliyor..."):
            
            # Gri seviyeye dönüştürme
            gray = cv2.cvtColor(img_resized, cv2.COLOR_RGB2GRAY)
            
            # Kullanıcının seçtiği değere göre pikselsel maske (Segmentation Mask) üretimi
            _, predicted_mask = cv2.threshold(gray, threshold_val, 255, cv2.THRESH_BINARY)
            
            # Maskeyi renklendirerek daha iyi bir görsel elde etme (Renkli Segment)
            colored_mask = cv2.applyColorMap(predicted_mask, cv2.COLORMAP_JET)
            colored_mask_rgb = cv2.cvtColor(colored_mask, cv2.COLOR_BGR2RGB)
            
            # 3. Sonuçları Yan Yana Gösterim Düzeni
            st.subheader("🎯 Bölütleme Analiz Sonuçları")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.image(img_resized, caption="Giriş Resmi (128x128)", use_container_width=True)
            with col2:
                st.image(predicted_mask, caption="İkili Maske (Binary Mask)", use_container_width=True)
            with col3:
                st.image(colored_mask_rgb, caption="Renkli Segment Haritası", use_container_width=True)
                
            st.success("Görüntü bölütleme işlemi başarıyla tamamlandı!")
