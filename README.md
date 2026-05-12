# Medicare Part D Medication Cost Analysis

An AI-powered analysis tool combining Python data analysis with Claude AI to surface medication cost patterns and intervention opportunities in Medicare Part D data.

Built as a portfolio project to demonstrate healthcare data analysis, prompt engineering, and AI product development skills.

---

## What This Project Does

Analyzes 2023 CMS Medicare Part D prescriber data across six dimensions:

1. **Brand vs Generic Split** — where spend is concentrated and what the cost/beneficiary gap looks like
2. **Top Specialties by Total Cost** — which specialties drive the most Part D expenditure
3. **Brand vs Generic by Specialty** — where biosimilar and generic switching opportunities exist
4. **Average Cost per Beneficiary by State** — geographic variation in drug cost burden
5. **Top 20 Drugs by Total Cost** — highest-priority intervention targets by spend
6. **Cost per Beneficiary by Specialty** — which specialties drive the highest drug burden per patient, normalized for volume

Each analysis is paired with Claude AI-generated insights that provide clinical context and a concrete intervention recommendation.

---

## Project Structure

```
medicare-partd-analysis/
│
├── data/
│   ├── raw/
│   │   └── 2023/
│   │       └── MUP_DPR_RY25_P04_V10_DY23_NPIBN.csv   # CMS source data (not committed)
│   └── processed/
│       └── medicare_partd_cleaned.csv                  # Cleaned output (not committed)
│
├── notebooks/
│   └── medicare_partd_analysis.ipynb                   # Full EDA and analysis walkthrough
│
├── outputs/
│   └── *.png                                           # Chart exports
│
├── app.py                                              # Streamlit application
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## Data Source

**CMS Medicare Part D Prescribers by Provider and Drug (2023)**

- Source: [data.cms.gov](https://data.cms.gov)
- Search: *Medicare Part D Prescribers by Provider and Drug*
- Download the most recent year as CSV
- Free, no authentication required

> The raw and processed data files are not committed to this repository due to file size. Download the CSV from CMS and place it at `data/raw/2023/MUP_DPR_RY25_P04_V10_DY23_NPIBN.csv` before running.

---

## Setup

**1. Clone the repository**
```bash
git clone https://github.com/dipikaa12/medicare-partd-analysis.git
cd medicare-partd-analysis
```

**2. Create and activate a virtual environment**
```bash
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Add your Anthropic API key**
```bash
cp .env.example .env
# Edit .env and add your key
```

**5. Download the CMS data**

Download from [data.cms.gov](https://data.cms.gov) and place at:
```
data/raw/2023/MUP_DPR_RY25_P04_V10_DY23_NPIBN.csv
```

**6. Run the cleaning script**
```bash
python notebooks/medicare_partd_analysis.ipynb
```

Or open the notebook directly in Jupyter and run all cells in order.

**7. Launch the Streamlit app**
```bash
streamlit run app.py
```

---

## Requirements

```
pandas
numpy
matplotlib
seaborn
streamlit
anthropic
jupyter
python-dotenv
```

---

## Key Design Decision: Prompt Engineering

The most important product decision in this project was prompt design for the Claude AI insights layer.

A generic prompt produced shallow, generic output. Adding clinical context — specifically framing the goal as identifying how prescriber specialty drives the brand vs generic split and its impact on Part D expenditure — shifted Claude from summarizing data to producing recommendations specific enough to inform a real product roadmap.

This is the core judgment call in any healthcare AI product: the prompt determines what kind of analyst the model becomes.

---

## What Was Deliberately Left Out

The original design included an outlier provider analysis using z-scores to flag high-cost prescribers. This was removed because the CMS dataset aggregates claims by whatever NPI appears on the claim — meaning a single NPI can represent a solo practitioner or a 200-physician group practice. Z-score comparison across provider types in the same specialty is not meaningful under those conditions. Cost per beneficiary by specialty was used instead, which normalizes for volume and is comparable across provider types.

---

## License

MIT
