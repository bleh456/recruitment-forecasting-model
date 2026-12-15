# Recruitment Forecasting Model

An end-to-end data science and predictive analytics solution designed to forecast future hiring demand, estimate role-level time-to-hire, and optimize recruiter capacity and sourcing budgets.

**Project Deadline:** January 1, 2027   
**Dataset:** Human Resources Data Set (`data/raw/HRDataset_v14.csv`)

---

## Project Structure

```text
recruitment-forecasting-model/
├── data/
│   ├── raw/                  # Original unmodified dataset (HRDataset_v14.csv)
│   └── processed/            # Cleaned data, engineered features, and chronological train/test splits
├── notebooks/                # Jupyter notebooks for EDA, forecasting models, and funnel analysis
├── src/                      # Modular Python scripts for preprocessing, modeling, and optimization
├── dashboard/                # Interactive visualization app (Streamlit / Web UI)
├── docs/                     # Feature documentation, data dictionary, and final project report
├── .gitignore
├── requirements.txt          # Python dependencies
└── README.md