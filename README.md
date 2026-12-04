# 🛡️ Rakshak – TB & Pneumonia Screening System

Rakshak is an educational machine learning project designed to explore screening workflows for **Tuberculosis (TB)** and **Pneumonia** using patient symptoms, health-related inputs, and experimental chest X-ray analysis.

The project combines **Machine Learning and Generative AI** to demonstrate how different AI technologies can work together in a single application.

> ⚠️ **Disclaimer:** Rakshak is an educational prototype, not a clinically validated medical device. It must not be used for medical diagnosis or treatment decisions. Always consult a qualified healthcare professional for medical concerns.

## 🚀 Features

- Separate screening options for Tuberculosis and Pneumonia.
- Patient symptom and health-related input collection.
- Logistic Regression models using Scikit-learn.
- Chest X-ray image upload support.
- Gemini API integration for experimental X-ray analysis.
- Automated scoring based on selected X-ray features.
- Model predictions with positive-class probability estimates.

## 🧠 Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- Google Gemini API
- Google Colab

## 📂 Project Structure

```text
Rakshak-Disease-Screening-System/
│
├── Rakshak.py
├── tb_screening.csv
├── pneumonia_screening_synthetic_dataset.csv
├── requirements.txt
├── README.md
└── .gitignore
```

## 📊 Datasets

This project uses two synthetic datasets, each containing 1,000 records.

### 1. Tuberculosis Dataset

File: `tb_screening.csv`

Includes features such as:
- Cough duration
- Weight loss
- Night sweats
- TB contact history
- X-ray score
- TB target label

### 2. Pneumonia Dataset

File: `pneumonia_screening_synthetic_dataset.csv`

Includes features such as:
- Age
- Fever
- Cough
- Breathlessness
- Chest pain
- Fatigue
- Oxygen saturation
- X-ray score
- Pneumonia target label

**Note:** Both datasets are synthetic and intended only for educational experimentation. Their X-ray scores were not generated from real chest X-rays using Gemini.

## ⚙️ How It Works

1. The user selects either Tuberculosis or Pneumonia screening.
2. The application collects the required patient information.
3. The user uploads a chest X-ray image.
4. Google Gemini analyses the image and returns experimental observations and a score.
5. The corresponding dataset is loaded.
6. Features are scaled and a Logistic Regression model is trained.
7. The application displays the model output and probability estimate.

## 💻 Installation and Setup

Rakshak is currently designed to run in **Google Colab**.

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY-NAME.git
```

### Step 2: Install Dependencies

```python
!pip install numpy pandas scikit-learn google-genai
```

### Step 3: Upload Project Files

Upload the Python file and both CSV datasets to your Google Colab session.

### Step 4: Configure Gemini API Key

1. Open the Secrets section in Google Colab.
2. Create a secret named `GOOGLE_API_KEY`.
3. Add your Gemini API key.
4. Enable notebook access to the secret.

### Step 5: Run the Application

```python
%run /content/Rakshak.py
```

## 🔐 API Key Security

- Never upload your Gemini API key to GitHub.
- Do not hardcode API keys in Python files.
- Use Google Colab Secrets to store sensitive credentials.

## ⚠️ Limitations

- The datasets are synthetic and do not represent real patient populations.
- The X-ray scoring rubrics are experimental and not clinically validated.
- Gemini-generated observations may be inaccurate.
- Synthetic training scores may differ from scores generated from real X-ray images.
- The model has not undergone clinical evaluation.
- Model probability estimates are not medically calibrated.

## 🔮 Future Improvements

- Use properly labelled real-world research datasets.
- Explore dedicated
