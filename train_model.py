import logging
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, accuracy_score
import joblib

# ڕێکخستنی سیستەمی لۆگ بۆ نیشاندانی هەنگاوەکان بە پڕۆفیشناڵی
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def train_advanced_classifier():
    logging.info("دەستپێکردنی پڕۆسەی ڕاهێنانی مۆدێلەکە...")
    
    # هەڵبژاردنی چوار بابەتە سەرەکییەکە
    categories = [
        'rec.sport.baseball',      
        'sci.space',               
        'comp.graphics',           
        'talk.politics.mideast'    
    ]
    
    logging.info("لە داگرتنی داتاسێتەکەدایە لە سێرڤەرەکانی scikit-learn (ڕەنگە چەند چرکەیەک بخایەنێت)...")
    train_data = fetch_20newsgroups(subset='train', categories=categories, random_state=42)
    test_data = fetch_20newsgroups(subset='test', categories=categories, random_state=42)
    
    logging.info(f"ژمارەی ئەو دەقانەی کە بۆ ڕاهێنان بەکاردێن: {len(train_data.data)}")
    
    # دروستکردنی پڕۆسەیەکە کە وشە بێماناکانی ئینگلیزی (وەک the, is, at) لادەبات بۆ ئەوەی زیرەکتر بێت
    logging.info("دروستکردنی مۆدێلی TF-IDF و Naive Bayes...")
    model = make_pipeline(
        TfidfVectorizer(stop_words='english', max_df=0.7), 
        MultinomialNB(alpha=0.1)
    )
    
    logging.info("ڕاهێنان (Training) دەستی پێکرد...")
    model.fit(train_data.data, train_data.target)
    
    logging.info("هەڵسەنگاندنی ئاستی مۆدێلەکە (Evaluation)...")
    predictions = model.predict(test_data.data)
    acc = accuracy_score(test_data.target, predictions)
    
    logging.info(f"ڕێژەی سەرکەوتنی مۆدێلەکە (Accuracy): {acc * 100:.2f}%")
    print("\n--- ڕاپۆرتی شیکاری ورد ---")
    print(classification_report(test_data.target, predictions, target_names=train_data.target_names))
    
    # پاشەکەوتکردنی مۆدێلەکە
    joblib.dump(model, 'text_classifier_model.pkl')
    joblib.dump(train_data.target_names, 'target_names.pkl')
    logging.info("مۆدێلەکە بە سەرکەوتوویی سەیڤ کرا بۆ بەکارهێنان لە ڕووکارەکەدا.")

if __name__ == "__main__":
    train_advanced_classifier()