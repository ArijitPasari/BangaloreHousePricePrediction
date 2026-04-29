# Bangalore House Price Prediction

Streamlit web app for Bangalore home price prediction using a trained Random Forest model.

## 1. Local Run

```powershell
pip install -r requirements.txt
streamlit run app.py
```

App opens at `http://localhost:8501`.

## 2. Deploy on Render (Recommended)

This project includes a `Dockerfile` and `render.yaml`, so deployment is straightforward.

1. Put this project in a GitHub repo.
2. Make sure Git LFS is enabled (required because `random_forest_model.joblib` is large).
3. In Render: `New +` -> `Blueprint`.
4. Connect your GitHub repo and deploy.
5. Render detects `render.yaml` and starts the app automatically.

## 3. Important: Git LFS for Model File

GitHub blocks files larger than 100 MB unless Git LFS is used.

This repo already has:
- `.gitattributes` with `*.joblib filter=lfs diff=lfs merge=lfs -text`

Run these commands once on your machine before pushing:

```powershell
git lfs install
git add .gitattributes random_forest_model.joblib
git commit -m "Track model with Git LFS"
```

Then push normally.

## 4. Manual Docker Deploy (Any Platform)

```powershell
docker build -t bangalore-price-app .
docker run -p 8501:8501 bangalore-price-app
```

Then open `http://localhost:8501`.
