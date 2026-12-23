"""TF-IDF word n-grams with a linear SVM."""
import json
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from harness import load_data,evaluate
_,train,_=load_data()
pipe=make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True),LinearSVC(random_state=42))
pipe.fit(train.text,train.label)
def predict(text): return pipe.predict([text])[0]
def top_features(n=8):
    vec,clf=pipe.steps[0][1],pipe.steps[1][1];names=vec.get_feature_names_out()
    return {cls:[str(names[i]) for i in row.argsort()[-n:][::-1]] for cls,row in zip(clf.classes_,clf.coef_)}
if __name__=="__main__":
    evaluate("tfidf_svm",predict)
    Path("outputs/top_features.json").write_text(json.dumps(top_features(),indent=2))
    print(json.dumps(top_features(),indent=2))
