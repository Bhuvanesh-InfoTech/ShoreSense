import joblib

def load_nlp(path='models/nlp_models.joblib'):
    return joblib.load(path)

def extract_report(text, models):
    if not text or not text.strip():
        raise ValueError('Please type a description.')
    return {t: str(m.predict([text])[0]) for t, m in models.items()}
