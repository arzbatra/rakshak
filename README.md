Rakshak – TB and Pneumonia Screening System
Rakshak is an educational machine learning project that demonstrates a simple screening workflow for Tuberculosis (TB) and Pneumonia. It uses Logistic Regression with Scikit-learn to classify tabular patient features and the Gemini API to analyse an uploaded chest X-ray and return an experimental feature score.
Disclaimer: Rakshak is a student learning project, not a medical device. It is not clinically validated and must not be used to diagnose, rule out, or make treatment decisions about any disease. Anyone with health concerns should consult a qualified healthcare professional.

Features
- Menu to select Tuberculosis or Pneumonia screening.
- Separate tabular datasets for the two project pathways.
- Logistic Regression model with feature scaling.
- Patient symptom and measurement inputs.
- Gemini API integration for chest X-ray feature observations and an experimental score out of 10.
- Positive-class probability displayed as a model estimate.
Technologies Used
- Python
- NumPy
- Pandas
- Scikit-learn
- Google Gemini API (google-genai)
- Google Colab
Repository Files
File	Description
Rakshak.py	Main Python program
tb_screening.csv	Synthetic TB screening dataset
pneumonia_screening_synthetic_dataset.csv	Synthetic pneumonia screening dataset
requirements.txt	Python package dependencies
.gitignore	Files excluded from Git


Dataset Information
Tuberculosis dataset
tb_screening.csv contains 1,000 synthetic records with these columns:
- patient_id
- cough_weeks
- weight_loss_kg
- night_sweats
- contact_case
- xray_score
- tb – target label (0 or 1)
Pneumonia dataset
pneumonia_screening_synthetic_dataset.csv contains 1,000 synthetic records with these columns:
- patient_id
- age
- fever
- cough
- breathlessness
- chest_pain
- fatigue
- oxygen_saturation
- xray_score
- pneumonia – target label (0 or 1)
Dataset limitation: Both datasets are synthetic and intended for learning and experimentation. In particular, the X-ray scores in the training datasets were generated as synthetic tabular values; they were not obtained by running the Gemini image analysis rubric on real X-ray images. Consequently, the Gemini-generated score at prediction time may not have the same distribution or meaning as the training feature. The resulting predictions and probabilities are not evidence of clinical performance.
Machine Learning Workflow
1. Load the selected CSV dataset using Pandas.
2. Separate input features (X) and target label (y).
3. Split the data into training and testing sets using train_test_split.
4. Scale features using StandardScaler.
5. Train a LogisticRegression model.
6. Collect patient inputs.
7. Upload a chest X-ray for Gemini to produce an experimental feature score.
8. Pass the patient inputs to the trained model and display its output.
Setup and Usage
The current program is written for Google Colab because it uses google.colab.files and google.colab.userdata.
1. Open Google Colab and create a new notebook.
2. Upload Rakshak.py and both CSV datasets to the Colab session, or paste the Python program into a notebook cell.
3. Add your Gemini API key in Colab Secrets with the exact name GOOGLE_API_KEY.
4. Make sure notebook access to that secret is enabled.
5. Install the dependencies if needed:
   !pip install numpy pandas scikit-learn google-genai
6. Run the program.
7. Select 1 for Tuberculosis or 2 for Pneumonia.
8. Enter the requested patient information and upload a JPG, PNG, or WEBP chest X-ray when prompted.
The program currently reads the CSV files from /content/, so upload both CSV files to the root of the Colab session.
API Key Security
- Do not write your Gemini API key directly in the source code.
- Do not commit API keys, .env files, or secret configuration files to GitHub.
- Use Google Colab Secrets and the GOOGLE_API_KEY secret name.
Important Limitations
- The datasets are synthetic, not real patient records or clinically labelled medical datasets.
- The X-ray scoring rubrics are experimental and have not been clinically validated.
- Gemini's image observations may be incorrect or incomplete.
- The model has not been validated for clinical use.
- A negative output does not rule out disease, and a positive output does not confirm disease.
- The displayed probability is a model estimate, not a patient's medically calibrated probability of disease.
Future Improvements
- Train and evaluate models using suitable, properly labelled real-world research datasets.
- Train a dedicated image classification model on chest X-ray images.
- Evaluate performance with appropriate metrics, including precision, recall, F1-score, ROC-AUC, and confusion matrices.
- Improve input validation and user interface.
- Validate the complete workflow before making any claims about performance.
Created as an educational machine learning project.
