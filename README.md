# Time-Series Foundation Models vs ARIMA

**Can a pretrained AI model forecast Indian inflation and sales with zero training? A benchmark of Amazon Chronos and Google TimesFM against classical statistical models.**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?style=flat&logo=huggingface&logoColor=black)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)

**Live demo:** _add link_  ·  **Screenshot:** _add to `assets/`_

---

## Research Question
Large language models changed NLP by pretraining on huge amounts of text. **Time-series foundation models** do the same for forecasting: they're pretrained on millions of series and can forecast a new one *zero-shot*. Do they actually beat well-tuned ARIMA on real economic data?

## Approach
1. **Datasets:** Indian CPI inflation, IIP (industrial production), and a retail sales dataset.
2. **Classical models:** Seasonal Naive, ARIMA/SARIMA (auto-tuned), ETS, Prophet.
3. **Foundation models (zero-shot):** Amazon **Chronos**, Google **TimesFM**.
4. **Fair evaluation:** rolling-origin backtesting over multiple forecast windows.
5. **Metrics:** MASE, sMAPE, and prediction-interval coverage.

## Key Features
- Leaderboard of models across datasets and horizons
- Forecast charts with uncertainty bands
- Upload your own CSV and compare all models on it

## Tech Stack
Python · Chronos (`chronos-forecasting`) · TimesFM · statsmodels · statsforecast · Prophet · Streamlit

## Results (MASE, lower is better)
| Model | CPI | IIP | Retail sales |
|---|---|---|---|
| Seasonal Naive | _TBD_ | _TBD_ | _TBD_ |
| SARIMA | _TBD_ | _TBD_ | _TBD_ |
| Prophet | _TBD_ | _TBD_ | _TBD_ |
| Chronos (zero-shot) | _TBD_ | _TBD_ | _TBD_ |
| TimesFM (zero-shot) | _TBD_ | _TBD_ | _TBD_ |

## Key Findings
_Write 3 bullet points here after running, e.g. where foundation models win, where ARIMA still wins, and why._

## Getting Started
```bash
git clone https://github.com/chhavikainth/timeseries-foundation-models.git
cd timeseries-foundation-models
pip install -r requirements.txt
python src/benchmark.py
streamlit run app.py
```

## Project Structure
```
├── app.py               # Streamlit leaderboard + upload
├── src/
│   ├── data.py          # dataset loading
│   ├── models.py        # classical + foundation model wrappers
│   └── benchmark.py     # rolling backtest + metrics
├── results/             # saved scores and charts
└── requirements.txt
```

## Acknowledgements
Chronos: Ansari et al., 2024 (Amazon) · TimesFM: Das et al., 2024 (Google Research) · Data: MOSPI, RBI DBIE

---

**Author:** Chhavi Kainth · [LinkedIn](https://linkedin.com/in/chhavikainth) · [GitHub](https://github.com/chhavikainth)
