# --- BU KISIM EN BAŞA EKLENDİ: TensorFlow'u Devre Dışı Bırak ---
import os
# TensorFlow'u tamamen kapatıp PyTorch'u kullanmaya zorluyoruz.
# Bu, Keras 3 hatasını kökten çözecektir.
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"

# Diğer importlar bundan SONRA gelmeli
import streamlit as st
from transformers import pipeline
import plotly.graph_objects as go
import requests
import torch
import unicodedata   # ← EKLENDİ

# --- KOD NORMALİZASYON FONKSİYONU (EKLENDİ) ---
def normalize_code(code_string):
    """
    Kopyala-yapıştır, dosya yükleme ve GitHub arasındaki
    format farklarını azaltır. Model her zaman benzer formda input görür.
    """
    if not code_string:
        return ""

    # Unicode normalize (smart quote, NBSP vb.)
    code_string = unicodedata.normalize("NFKC", code_string)

    # Non-breaking space → normal boşluk
    code_string = code_string.replace("\u00A0", " ")

    # Satır sonlarını standartlaştır (Windows/Mac -> Unix)
    code_string = code_string.replace("\r\n", "\n").replace("\r", "\n")

    # Tab karakterlerini 4 boşluğa çevir
    code_string = code_string.replace("\t", "    ")

    # Her satırın sonundaki gereksiz boşlukları sil
    code_string = "\n".join(line.rstrip() for line in code_string.split("\n"))

    # Baştaki/sondaki boşlukları kırp
    return code_string.strip()

# --- Sayfa Ayarları ---
st.set_page_config(page_title="AI Code Detector", page_icon="🤖", layout="centered")

# --- ÖZEL CSS: Buton Rengini Yeşil Yapma ---
# Streamlit'in varsayılan buton stilini eziyoruz.
st.markdown("""
<style>
div.stButton > button:first-child {
    background-color: #2ecc71 !important; /* Yeşil Renk */
    color: white !important;
    border: none !important;
    font-weight: bold !important;
    padding: 0.5rem 1rem !important;
    border-radius: 5px !important;
}
/* Üzerine gelince veya tıklanınca rengi biraz koyulaştır */
div.stButton > button:hover, div.stButton > button:active {
    background-color: #27ae60 !important; /* Koyu Yeşil */
}
</style>
""", unsafe_allow_html=True)

# --- Modeli Yükleme (Cache kullanarak hızlandırıyoruz) ---
@st.cache_resource
def load_model():
    model_path = "./llm_vs_human_model"  # Model klasörünüzün adı
    
    # GPU kontrolü
    device = 0 if torch.cuda.is_available() else -1
    
    try:
        # Burada task'ı belirtmek daha güvenlidir
        classifier = pipeline("text-classification", model=model_path, tokenizer=model_path, device=device)
        return classifier
    except Exception as e:
        # Hatayı daha belirgin gösterelim
        st.error(f"🚨 Model yüklenirken kritik bir hata oluştu:\n\n{e}")
        return None

classifier = load_model()

# --- Grafik Çizim Fonksiyonu (Gösterge/Gauge) ---
def create_gauge_chart(ai_probability):
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = ai_probability,
        title = {'text': "AI (Yapay Zeka) Olasılığı", 'font': {'size': 20}},
        number = {'suffix': "%", 'font': {'size': 26, 'color': "black"}},
        gauge = {
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "black"},
            'bar': {'color': "rgba(0,0,0,0)"}, 
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 50], 'color': "#2ecc71"},   # 0-50 arası YEŞİL (İnsan)
                {'range': [50, 100], 'color': "#e74c3c"}  # 50-100 arası KIRMIZI (AI)
            ],
            'threshold': {
                'line': {'color': "black", 'width': 4},
                'thickness': 0.75,
                'value': ai_probability
            }
        }
    ))
    fig.update_layout(height=300, margin={'t': 0, 'b': 0})
    return fig

# --- GitHub'dan Kod Çekme Yardımcısı ---
def get_github_code(url):
    if "github.com" in url and "blob" in url:
        url = url.replace("github.com", "raw.githubusercontent.com").replace("/blob/", "/")
    
    try:
        response = requests.get(url)
        if response.status_code == 200:
            return response.text
        else:
            return None
    except:
        return None

# --- Arayüz Tasarımı ---
st.title("🤖 LLM vs Human: Kod Analizörü")
st.markdown("Bu araç, verilen kodun **İnsan** tarafından mı yoksa **Yapay Zeka** tarafından mı yazıldığını tahmin eder.")

if classifier is None:
    st.warning("⚠️ Model yüklenemediği için analiz yapılamıyor. Lütfen yukarıdaki hatayı kontrol edin.")
else:
    # Sekmeler (Tabs) Oluşturma
    tab1, tab2, tab3 = st.tabs(["📝 Kodu Yapıştır", "📂 Dosya Yükle", "🔗 GitHub Linki"])

    code_content = ""

    # 1. YÖNTEM: Kodu Yapıştır
    with tab1:
        code_input = st.text_area("Analiz edilecek kodu buraya yapıştırın:", height=250, key="text_input")
        if code_input:
            code_content = code_input

    # 2. YÖNTEM: Dosya Yükle
    with tab2:
        uploaded_file = st.file_uploader("Bir kod dosyası yükleyin (.py, .txt, .js, .cpp)", type=['py', 'txt', 'js', 'java', 'cpp', 'c', 'cs', 'php'])
        if uploaded_file is not None:
            try:
                code_content = uploaded_file.read().decode("utf-8")
                with st.expander("Dosya İçeriğini Görüntüle"):
                    st.code(code_content[:1000] + ("..." if len(code_content) > 1000 else ""), language='python')
            except:
                st.error("Dosya okunamadı. Lütfen UTF-8 formatında bir metin dosyası olduğundan emin olun.")

    # 3. YÖNTEM: GitHub Linki
    with tab3:
        github_url = st.text_input("GitHub Dosya Linkini Yapıştırın (Örn: https://github.com/.../main.py)")
        if github_url:
            with st.spinner("GitHub'dan kod çekiliyor..."):
                fetched_code = get_github_code(github_url)
                if fetched_code:
                    code_content = fetched_code
                    st.success("Kod başarıyla çekildi!")
                    with st.expander("Kodu Görüntüle"):
                        st.code(code_content[:1000] + ("..." if len(code_content) > 1000 else ""), language='python')
                else:
                    st.error("Kod çekilemedi. Linkin herkese açık ve geçerli olduğundan emin olun.")

    # --- Analiz Butonu ve Sonuçlar ---
    if st.button("🔍 Analiz Et", type="primary"):
        if not code_content or len(code_content.strip()) < 10:
            st.warning("Lütfen analiz etmek için geçerli bir kod girin (En az 10 karakter).")
        else:
            with st.spinner("Yapay Zeka kodu inceliyor..."):
                # --- KRİTİK: ÖNCE NORMALİZE ET ---
                clean_code = normalize_code(code_content)

                # Tahmin Yap
                result = classifier(clean_code, truncation=True, max_length=512) 
                
                label = result[0]['label']
                score = result[0]['score']

                # Ham AI skorunu hesapla
                if label == "LABEL_1":
                    raw_ai_prob = score * 100
                else:
                    raw_ai_prob = (1 - score) * 100
                
                # --- AKILLI GÖSTERİM MANTIĞI ---
                if raw_ai_prob < 50:
                    # İNSAN Tarafı Baskın
                    display_score = 100 - raw_ai_prob
                    title_text = "İnsan Yazımı Olasılığı"
                    bar_color = "#2ecc71" # Yeşil
                    result_msg = "İNSAN YAZIMI"
                    result_icon = "✅"
                    msg_color = "success"
                    explanation = "Kodun yapısı, değişken isimlendirmeleri ve mantık akışı bir **İnsan** tarafından yazıldığını gösteriyor."
                else:
                    # AI Tarafı Baskın
                    display_score = raw_ai_prob
                    title_text = "Yapay Zeka (AI) Olasılığı"
                    bar_color = "#e74c3c" # Kırmızı
                    result_msg = "YAPAY ZEKA (LLM)"
                    result_icon = "🤖"
                    msg_color = "error"
                    explanation = "Kodun kalıpları ve düzeni **ChatGPT/LLM** modellerinin karakteristik özelliklerini taşıyor."

                # --- Grafiği Güncelle (Dinamik Renk ve Başlık) ---
                fig = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = display_score,
                    title = {'text': title_text, 'font': {'size': 20}},
                    number = {'suffix': "%", 'font': {'size': 30, 'color': bar_color}},
                    gauge = {
                        'axis': {'range': [0, 100], 'tickwidth': 1},
                        'bar': {'color': bar_color, 'thickness': 0.8}, 
                        'bgcolor': "white",
                        'borderwidth': 2,
                        'bordercolor': "gray",
                        'steps': [
                            {'range': [0, 100], 'color': "#f0f2f6"}
                        ],
                    }
                ))
                fig.update_layout(height=300, margin={'t': 0, 'b': 0})
                
                # --- Sonuçları Ekrana Bas ---
                st.markdown("---")
                col1, col2 = st.columns([1.5, 1])
                
                with col1:
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    st.subheader("Analiz Sonucu")
                    if msg_color == "success":
                        st.success(f"{result_icon} **{result_msg}**")
                    else:
                        st.error(f"{result_icon} **{result_msg}**")
                    
                    st.write(explanation)
                    
                    # Büyük Skor Kartı  
                    st.metric(label="Güven Skoru", value=f"%{display_score:.2f}")