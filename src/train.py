from pathlib import Path

import joblib
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ['alcohol', 'flavanoids', 'color_intensity', 'proline']
MODEL_PATH = Path(__file__).resolve().parent.parent / 'models' / 'wine_model.joblib'


def main():
    data = load_wine(as_frame=True)
    X = data.data[FEATURES].to_numpy()
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(X, data.target)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({'model': model, 'classes': [str(n) for n in data.target_names]}, MODEL_PATH)
    print(f'Saved model to {MODEL_PATH}')


if __name__ == '__main__':
    main()
