# DisasterLens
### AI-Powered Humanitarian Disaster Tweet Classification

DisasterLens is an NLP-based machine learning project that classifies disaster-related social media posts into 10 humanitarian categories. It aims to help identify useful information from social media during emergencies.

## Project Overview

During natural disasters, social media platforms contain large amounts of information about rescue efforts, urgent needs, infrastructure damage, evacuations and public safety.

DisasterLens uses Natural Language Processing (NLP) and machine learning to automatically categorize these posts.

## 🚀 Live Demo

Try DisasterLens here:

https://disasterlens-shreya.streamlit.app/

## 💻 GitHub Repository

https://github.com/shvarne/DisasterLens

## Key Features

- Classifies tweets into 10 humanitarian categories.
- Text preprocessing and TF-IDF feature extraction.
- Compares multiple machine learning algorithms.
- Uses a tuned Linear Support Vector Machine (Linear SVM).
- Interactive Streamlit web application.

## Dataset

**Dataset:** HumAID (Humanitarian Dataset)

- Total records: 76,484
- Training records: 53,531
- Validation records: 7,793
- Testing records: 15,160
- Number of categories: 10

The dataset contains disaster-related tweets labelled with humanitarian information categories.

## Methodology

1. Data loading and exploratory data analysis.
2. Text cleaning and preprocessing.
3. TF-IDF feature extraction using unigrams and bigrams.
4. Model training and comparison:
   - Logistic Regression
   - Linear Support Vector Machine
   - Multinomial Naive Bayes
5. Hyperparameter tuning.
6. Final evaluation on the held-out test dataset.
7. Streamlit application development.

## Model Performance

The final selected model is Linear SVM with C = 0.1 and 20,000 TF-IDF features.

| Metric | Test Result |
|---|---:|
| Accuracy | **74.55%** |
| Macro F1-score | **0.720** |
| Weighted F1-score | **0.740** |

## Humanitarian Categories

1. Rescue, Volunteering or Donation Effort
2. Other Relevant Information
3. Sympathy and Support
4. Infrastructure and Utility Damage
5. Injured or Dead People
6. Not Humanitarian
7. Caution and Advice
8. Displaced People and Evacuations
9. Requests or Urgent Needs
10. Missing or Found People

## Tech Stack

- Python
- Pandas and NumPy
- Scikit-learn
- TF-IDF
- Linear SVM
- Streamlit
- Joblib
- Jupyter Notebook

## Project Structure

```text
DisasterLens/
├── app/
│   └── app.py
├── data/
├── models/
│   ├── disasterlens_model.pkl
│   └── tfidf_vectorizer.pkl
├── notebooks/
│   └── 01_disasterlens_model_development.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

## Run Locally

Clone the repository:

```bash
git clone <your-github-repository-url>
cd DisasterLens
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app/app.py
```

Ensure the trained model and TF-IDF vectorizer are available in the `models/` directory.

## Limitations

- Classification performance varies across humanitarian categories.
- Some categories have fewer training examples than others.
- The model predicts one category per tweet and may not capture every aspect of a complex disaster-related post.

## Future Improvements

- Develop an interactive dashboard for humanitarian insights.
- Improve classification of underrepresented categories.
- Explore advanced NLP models and contextual embeddings.
- Deploy the application for public access.

## Application Screenshots

### Homepage
![Homepage](screenshots/disasterlens-home.png)

### Prediction Result
![Prediction](screenshots/disasterlens-prediction.png)

### Caution and Advice
![Caution](screenshots/disasterlens-caution.png)

---

**DisasterLens | NLP & Machine Learning Project**