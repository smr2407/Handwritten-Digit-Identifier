# DLTask2

Open DLTask2.html alongside DLTask2.pdf for the portable version. It runs the exported forest locally. The full website uses index.html and a FastAPI backend.

## Run on Windows PowerShell with Python 3.12
From the extracted project folder run

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m uvicorn app:app --port 8000

Open http://127.0.0.1:8000 or /docs for the API. Choose training or test images and use Next. Select Draw your own to draw a digit and click Predict. Try a tall centered figure.

## Reproduce the experiment
Use the virtual environment Python to run train.py. It writes model.joblib, samples.json and scores.json. Run export.py to refresh the portable forest. Install reportlab==4.4.10 to run report.py. Narrative and captions refer to this fixed experiment. Use only the supplied or locally trained model file. Joblib files can execute code.

## Render deployment
Push the extracted files to a GitHub repository with render.yaml in the repository root. In the Render dashboard choose New > Blueprint, connect the repository, review the free web service and deploy. Check /scores and a prediction on the resulting URL. No API keys are needed by the app.

Data from the scikit-learn Digits dataset, based on UCI Optical Recognition of Handwritten Digits by E. Alpaydin and C. Kaynak, https://doi.org/10.24432/C50P49. Pixel data reshaped and split for this demo. https://creativecommons.org/licenses/by/4.0/
