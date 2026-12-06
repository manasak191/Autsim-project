# ASD Early Screening: Facial Video Analysis

A Flask web app that analyses a short video of a child, samples frames, and uses a fine-tuned **ResNet18** model to flag facial and behavioural patterns associated with Autism Spectrum Disorder (ASD). It is built as an early **screening aid**, not a diagnostic tool.

## About Autism Spectrum Disorder

Autism Spectrum Disorder is a neurodevelopmental condition that affects how a person communicates, interacts with others, and experiences the world. It is called a "spectrum" because it shows up differently in every person.

**Common early signs in children**
- Limited or avoided eye contact
- Not responding to their name
- Delayed speech or limited use of gestures
- Repetitive movements or strong attachment to routines
- Unusual reactions to sound, light, or touch

**Why early screening matters**
- Signs often appear before age 3
- Early intervention (speech, occupational and behavioural therapy) improves communication and daily-life skills
- Early signs are easy to miss, so simple screening tools can help families seek a professional evaluation sooner

> ASD can only be diagnosed by a qualified clinician. This project does not replace that.

## How It Works

1. The user logs in (age must be 10 or below).
2. The user uploads a short video (mp4, avi, mov, mkv).
3. The video is converted to mp4 format.
4. Every 30th frame is extracted with OpenCV.
5. Each frame is classified by the ResNet18 model (ASD / Non-ASD).
6. The final result is a majority vote across frames, shown with a frame count and a screening level (Low / Medium / High).
7. For ASD-flagged results, the app shows general guidance on seeking professional evaluation and therapy.

## Tech Stack

- **Backend:** Flask, MySQL
- **ML:** PyTorch, torchvision (ResNet18, transfer learning), OpenCV, scikit-learn
- **Frontend:** HTML, CSS, JavaScript

## Project Structure

```
.
├── app/
│   ├── app.py            # Flask app (routes, login, video prediction)
│   ├── static/           # CSS, JS, images
│   └── templates/        # HTML pages
├── models/
│   ├── autism_classifier_best.pth
│   ├── class_mapping.json
│   └── training_metrics.json
├── training/
│   └── train_model.py    # Training with GroupKFold (no frame leakage)
├── data/
│   └── frames/           # Sample extracted frames
├── requirements.txt
├── .env.example
└── .gitignore
```

## How to Run

**Requirements:** Python 3.10+, MySQL, ffmpeg (on your PATH)

**1. Clone the repo**
```bash
git clone https://github.com/manasak191/ASD.git
cd ASD
```

**2. Create a virtual environment and install packages**
```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac/Linux
pip install -r requirements.txt
```

**3. Set up the environment file**
```bash
copy .env.example .env         # Windows
# cp .env.example .env         # Mac/Linux
```
Open `.env` and fill in all values:
```
MYSQL_HOST=localhost
MYSQL_USER=root
MYSQL_PASSWORD=your_password
MYSQL_DB=fake
SECRET_KEY=any-long-random-text
```

**4. Create the database**
```sql
CREATE DATABASE IF NOT EXISTS fake;
USE fake;
CREATE TABLE IF NOT EXISTS accounts (
  id INT AUTO_INCREMENT PRIMARY KEY,
  username VARCHAR(50) NOT NULL,
  password VARCHAR(255) NOT NULL,
  email VARCHAR(100)
);
```

**5. Start the app**
```bash
cd app
python app.py
```
Open **http://localhost:5000**, register an account, then log in with an age of 10 or below.

**Troubleshooting**
- `'NoneType' object has no attribute 'cursor'`: the MySQL values in `.env` are empty or wrong, or MySQL is not running.
- Video upload fails: check that `ffmpeg -version` works in your terminal.
- `mysqlclient` fails to install on Windows: install a prebuilt wheel or the MySQL C connector.

## Model Training

Training uses **5-fold GroupKFold cross-validation**, grouped by source video, so frames from the same video never appear in both training and validation. This avoids data leakage.

To retrain with new data:
1. Put extracted frames in `data/frames/ASD/` and `data/frames/NON_ASD/`, named so the source video can be recovered (e.g. `video3_frame90.jpg`).
2. Run:
   ```bash
   cd training
   python train_model.py
   ```

## Limitations and Future Work

- This is a research prototype, not a clinically validated tool.
- The model was trained on a limited dataset, so results should not be read as real-world diagnostic accuracy.
- Future work: train on a larger, more diverse, clinically labelled dataset, add gaze and emotion features, and validate with healthcare professionals.

## Disclaimer

This tool is for screening support and educational purposes only. It is not a medical device and does not provide a diagnosis. Please consult a qualified clinician for any developmental concerns.