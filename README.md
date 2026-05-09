# Detecting Uncertainty and Belief in Financial Text

Phase 2 implementation for a deep learning NLP project on epistemic stance classification in financial text. The classifier predicts whether a financial sentence is `factual`, `belief`, or `uncertain`.

Repository link used in the report: https://github.com/AdolfAoun/FinalProjectDeepLearning

## Run

```powershell
py -m pip install -r requirements.txt
py src/train_models.py --epochs 20
py src/make_report_pdf.py
```

The code includes three working models: LSTM, Transformer encoder, and a multimodal late-fusion model combining text tokens with structured epistemic/financial cue features.
