import numpy as np
import pandas as pd
import json
import mimetypes

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from google.colab import files, userdata
from google import genai
from google.genai import types


print('Welcome to Rakshak!')
print('This is a model designed to predict Tuberculosis and Pneumonia')

choose = int(input('1) For Tuberculosis\n2) For Pneumonia Detection\nEnter your choice: '))


api_key = userdata.get('GOOGLE_API_KEY')
client = genai.Client(api_key=api_key)


def analyse_xray(choose):

    uploaded = files.upload()

    if len(uploaded) == 0:
        raise ValueError("No image uploaded.")

    image_name = list(uploaded.keys())[0]
    image_bytes = uploaded[image_name]

    mime_type = mimetypes.guess_type(image_name)[0]

    if mime_type not in ['image/jpeg', 'image/png', 'image/webp']:
        raise ValueError("Please upload a JPG, PNG or WEBP image.")

    if choose == 1:

        prompt = """
        Analyse this chest X-ray for an educational tuberculosis
        screening machine learning project.

        Score the following five visible features.

        1. Lung opacities / infiltrates:
           0 = Absent
           1 = Mild or limited
           2 = Extensive

        2. Cavitation:
           0 = Absent
           1 = Suspected
           2 = Clearly visible

        3. Upper-lung involvement:
           0 = Absent
           1 = Unilateral
           2 = Bilateral

        4. Distribution of abnormalities:
           0 = No abnormality
           1 = Localized
           2 = Multifocal or widespread

        5. Volume loss / fibrotic changes:
           0 = Absent
           1 = Mild
           2 = Marked

        Add all five scores to calculate the total score out of 10.

        Do not diagnose tuberculosis.
        Do not guess if a feature cannot be assessed.
        If the image is not a chest X-ray, report that.

        Return ONLY JSON:

        {
            "is_chest_xray": true,
            "score_1": 0,
            "score_2": 0,
            "score_3": 0,
            "score_4": 0,
            "score_5": 0,
            "total_score": 0,
            "observations": "Brief description"
        }
        """

    elif choose == 2:

        prompt = """
        Analyse this chest X-ray for an educational pneumonia
        screening machine learning project.

        Score the following five visible features.

        1. Lung opacity:
           0 = Absent
           1 = Mild
           2 = Extensive

        2. Lung consolidation:
           0 = Absent
           1 = Limited
           2 = Extensive

        3. Distribution:
           0 = No visible abnormality
           1 = Localized abnormality
           2 = Bilateral or widespread abnormality

        4. Pleural effusion:
           0 = Absent
           1 = Small or suspected
           2 = Clearly visible

        5. Air bronchograms:
           0 = Absent
           1 = Limited
           2 = Clearly visible or extensive

        Add all five scores to calculate the total score out of 10.

        Do not diagnose pneumonia.
        Do not guess if a feature cannot be assessed.
        If the image is not a chest X-ray, report that.

        Return ONLY JSON:

        {
            "is_chest_xray": true,
            "score_1": 0,
            "score_2": 0,
            "score_3": 0,
            "score_4": 0,
            "score_5": 0,
            "total_score": 0,
            "observations": "Brief description"
        }
        """

    else:
        raise ValueError("Invalid choice.")

    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=[
            prompt,
            types.Part.from_bytes(
                data=image_bytes,
                mime_type=mime_type
            )
        ],
        config=types.GenerateContentConfig(
            response_mime_type='application/json'
        )
    )

    result = json.loads(response.text)

    if result['is_chest_xray'] is not True:
        raise ValueError("Please upload a valid chest X-ray.")

    scores = [
        result['score_1'],
        result['score_2'],
        result['score_3'],
        result['score_4'],
        result['score_5']
    ]

    for score in scores:

        if isinstance(score, bool) or not isinstance(score, (int, float)) or score not in [0, 1, 2]:
            raise ValueError("Gemini returned an invalid feature score.")

    xray_score = sum(scores)

    if result['total_score'] != xray_score:
        raise ValueError("Gemini returned an incorrect total score.")

    print("\nX-RAY OBSERVATIONS:")
    print(result['observations'])

    print("X-RAY SCORE:", xray_score, "/ 10")

    return xray_score


if choose == 1:

    print("\nTB SCREENING SYSTEM")

    data = pd.read_csv('/content/tb_screening.csv')

    X = data.drop(columns=['patient_id', 'tb'])
    y = data['tb']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight='balanced', max_iter=1000)
    )

    model.fit(X_train, y_train)

    cough_weeks = float(input("Enter cough duration in weeks: "))

    weight_loss_kg = float(input("Enter weight loss in kg: "))

    night_sweats = int(input("Night sweats? (1 = Yes, 0 = No): "))

    contact_case = int(input("Contact with TB patient? (1 = Yes, 0 = No): "))

    xray_score = analyse_xray(choose)

    analysis_on = pd.DataFrame([[
        cough_weeks,
        weight_loss_kg,
        night_sweats,
        contact_case,
        xray_score
    ]], columns=[
        'cough_weeks',
        'weight_loss_kg',
        'night_sweats',
        'contact_case',
        'xray_score'
    ])

    prediction = model.predict(analysis_on)

    probability = model.predict_proba(analysis_on)[0][1] * 100

    if prediction[0] == 1:

        print("\nModel Output: TB Positive")
        print("Please consult a qualified doctor for further evaluation.")

    else:

        print("\nModel Output: TB Negative")
        print("A negative model output does not rule out tuberculosis.")

    print("TB Positive Probability:", round(probability, 2), "%")

elif choose == 2:

    print("\nPNEUMONIA SCREENING SYSTEM")

    data = pd.read_csv('/content/pneumonia_screening_synthetic_dataset.csv')

    X = data.drop(columns=['patient_id', 'pneumonia'])
    y = data['pneumonia']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight='balanced', max_iter=1000)
    )

    model.fit(X_train, y_train)

    age = int(input("Enter patient age: "))

    fever = int(input("Fever? (1 = Yes, 0 = No): "))

    cough = int(input("Cough? (1 = Yes, 0 = No): "))

    breathlessness = int(input("Breathlessness? (1 = Yes, 0 = No): "))

    chest_pain = int(input("Chest pain? (1 = Yes, 0 = No): "))

    fatigue = int(input("Fatigue? (1 = Yes, 0 = No): "))

    oxygen_saturation = float(input("Enter oxygen saturation (%): "))

    xray_score = analyse_xray(choose)

    analysis_on = pd.DataFrame([[
        age,
        fever,
        cough,
        breathlessness,
        chest_pain,
        fatigue,
        oxygen_saturation,
        xray_score
    ]], columns=[
        'age',
        'fever',
        'cough',
        'breathlessness',
        'chest_pain',
        'fatigue',
        'oxygen_saturation',
        'xray_score'
    ])

    prediction = model.predict(analysis_on)

    probability = model.predict_proba(analysis_on)[0][1] * 100

    if prediction[0] == 1:

        print("\nModel Output: Pneumonia Positive")
        print("Please consult a qualified doctor for further evaluation.")

    else:

        print("\nModel Output: Pneumonia Negative")
        print("A negative model output does not rule out pneumonia.")

    print("Pneumonia Positive Probability:", round(probability, 2), "%")


else:

    print("Invalid choice! Please select 1 or 2.")

print('Disclaimer: Though this can predict the disease it is only an ML project designed to practice ML workflow.')
