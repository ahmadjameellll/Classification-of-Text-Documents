import streamlit as st
import joblib
import os
import pandas as pd
import matplotlib.pyplot as plt

# ڕێکخستنی شێوەی پەڕەکە بە ستایلێکی فراوان
st.set_page_config(page_title="Advanced Text Classifier", page_icon="📑", layout="wide")

# وەرگێڕانی ناوەکان
translation_dict = {
    'rec.sport.baseball': '⚾ وەرزش (بەیسبۆڵ)',
    'sci.space': '🚀 زانست و بۆشایی ئاسمان',
    'comp.graphics': '💻 تەکنەلۆجیا و گرافیک',
    'talk.politics.mideast': '🌍 سیاسەت'
}

@st.cache_resource
def load_model():
    if os.path.exists('text_classifier_model.pkl') and os.path.exists('target_names.pkl'):
        m = joblib.load('text_classifier_model.pkl')
        t = joblib.load('target_names.pkl')
        return m, t
    return None, None

model, target_names = load_model()

# دیزاینی لای چەپ (Sidebar)
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2942/2942803.png", width=100)
    st.title("دەربارەی پڕۆژەکە")
    st.info("""
    ئەم پڕۆژەیە مۆدێلێکی پێشکەوتووی (NLP) بەکاردەهێنێت. 
    پشت دەبەستێت بە ئەلگۆریتمی **Multinomial Naive Bayes** و **TF-IDF Vectorizer**.
    """)
    st.markdown("---")
    st.markdown("**دروستکراوە بۆ پڕۆتفۆلیۆی GitHub**")

# دیزاینی سەرەکی پەڕەکە
st.title("📑 پۆلێنکەری زیرەکی دەقەکان")
st.markdown("دەقێکی درێژ یان هەواڵێکی ئینگلیزی لێرە دابنێ بۆ ئەوەی بە شێوەیەکی زیرەک شیکاری بۆ بکرێت.")

if not model:
    st.error("⚠️ مۆدێلەکە نەدۆزرایەوە! تکایە لە تێرمیناڵەکە `python train_model.py` ڕەن بکە.")
else:
    # دابەشکردنی شاشەکە بۆ دوو بەش
    col1, col2 = st.columns([2, 1])
    
    with col1:
        user_input = st.text_area("دەقەکە لێرە بنووسە:", height=250)
        submit_button = st.button("شیکاری بکە 🔍", use_container_width=True)

    if submit_button:
        if user_input.strip() == "":
            st.warning("تکایە دەقێک بنووسە بۆ شیکردنەوە.")
        else:
            # وەرگرتنی پێشبینی و ڕێژەی ئەگەرەکان (Probabilities)
            prediction_idx = model.predict([user_input])[0]
            probabilities = model.predict_proba([user_input])[0]
            
            best_category_eng = target_names[prediction_idx]
            best_category_ku = translation_dict.get(best_category_eng, best_category_eng)
            
            with col2:
                st.markdown("### 🏆 ئەنجامی کۆتایی:")
                st.success(f"**{best_category_ku}**")
                
                # دروستکردنی دەیتافرەیم بۆ چارتەکە
                translated_names = [translation_dict.get(name, name) for name in target_names]
                prob_df = pd.DataFrame({
                    'بابەت': translated_names,
                    'ڕێژە': probabilities * 100
                }).sort_values(by='ڕێژە', ascending=True)

                # دروستکردنی چارتێکی جوان بە matplotlib
                st.markdown("### 📊 ڕێژەی شیکاری:")
                fig, ax = plt.subplots(figsize=(5, 3))
                ax.barh(prob_df['بابەت'], prob_df['ڕێژە'], color='skyblue')
                ax.set_xlabel('ڕێژەی سەدی (%)')
                ax.set_xlim(0, 100)
                st.pyplot(fig)