# Windows Setup & Usage Instructions

Follow these steps to download the pre-trained **Edge Acoustic Sensing** INT8 model and run pest sound classification on **Windows**.

---

## 1. Prerequisites
- **Python 3.10 – 3.14** installed on Windows ([python.org](https://www.python.org/downloads/))
- **Git** installed ([git-scm.com](https://git-scm.com/download/win))

---

## 2. Clone the Repository
Open **PowerShell** and run:
```powershell
git clone <YOUR_GITHUB_REPO_URL>
cd acoustic_ai
```

---

## 3. Install Python Dependencies
Create a virtual environment (or use your system Python) and install the required packages:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install tensorflow librosa soundfile numpy scipy scikit-learn matplotlib seaborn tqdm requests pytest
```

*(Note: If you only want to run inference with the included `models\pest_model_int8.tflite` and not retrain, `pip install tensorflow librosa soundfile numpy scipy` is sufficient.)*

---

## 4. Run Inference on a `.wav` File
The pre-trained INT8 model (`models\pest_model_int8.tflite`) and class labels (`models\class_names.json`) are already included in the repository.

Run classification on any `.wav` audio file:
```powershell
$env:PYTHONPATH="."
python src\inference\laptop_predict.py path\to\your_audio.wav
```

### Example Output
- **Known Pest**:
  `Prediction: Grylluscampestris (88.40% | Entropy: 0.21) [ALERT: PEST DETECTED]`
- **Unseen / Novel Insect**:
  `Prediction: unknown_insect (Top match: Grylluscampestris at 70.84%, Entropy: 0.45) [ALERT: UNKNOWN INSECT DETECTED]`
- **Background / Silence**:
  `Prediction: background (99.74% | Entropy: 0.01)`

Pass `--per-window` if you also want to inspect predictions for each 1-second slice:
```powershell
python src\inference\laptop_predict.py path\to\your_audio.wav --per-window
```

---

## 5. Run Unit Tests (Optional)
```powershell
$env:PYTHONPATH="."
pytest tests\test_pipeline.py -v
```
