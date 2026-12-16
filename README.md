# Intelligent Railway Reservation Assistant – Demo

## Run locally
1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Create a virtual environment (recommended):
   - Windows: `py -m venv venv`
   - Activate: `venv\\Scripts\\activate`
4. Install dependencies: `pip install -r requirements.txt`
5. Run: `python app.py`
6. Open `http://127.0.0.1:5000` in your browser.

## Included features
- Decision Tree and Random Forest classifiers.
- Hybrid probability averaging.
- Basic model test accuracy display.
- Tatkal preparation checklist (not automatic ticket booking).
- Browser voice input/output where supported.
- Content-based-style preference ranking over a small sample train catalogue.
- Lightweight interface and JSON API responses.

## Important academic limitations
- The ML training dataset is synthetic demo data generated in `app.py`. The displayed metrics are not real railway performance.
- The train catalogue is illustrative and is not live timetable, fare, availability or PNR data.
- Replace the synthetic data with a properly sourced and permitted historical dataset; define the target labels and features carefully; evaluate on a time-aware or otherwise leakage-safe holdout set.
- The Tatkal module does not log in to IRCTC, automate booking, bypass queues or make payments. It only prepares a checklist.
- The voice module uses browser speech capabilities and a simple rule-based response, not a full NLP model.
- This is a local prototype, not a publicly hosted website.
