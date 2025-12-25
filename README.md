# Document-Classifier
This project is an AI-powered document classification and KYC information extraction system.
It takes an image of an identity document, extracts text using OCR, classifies the document type, and extracts key KYC fields.

The system currently supports:

PAN Card

Driving License (DL)

Passport

It uses EasyOCR for text extraction and Google Gemini Pro for intelligent document classification.
If the AI model fails or gives uncertain results, a rule-based fallback mechanism ensures reliable classification.

🚀 Features

🖼️ Image-based document input

🔍 Text extraction using OCR

🤖 AI-based document classification

🛡️ Rule-based fallback classification

🧾 KYC field extraction for each document type

⚡ Fast and scalable architecture

🛠️ Tech Stack

Programming Language: Python

OCR Engine: EasyOCR

AI Model: Gemini Pro (LLM-based classification)

Image Processing: OpenCV

Backend Logic: Python Scripts

Data Handling: Regex & Rule-based Parsing

🧠 System Architecture
Image Input
   ↓
Text Extraction (EasyOCR)
   ↓
Document Classification
   ├── Gemini Pro (Primary)
   └── Rule-Based Matching (Fallback)
   ↓
KYC Field Extraction
   ↓
Structured Output (JSON)

🔍 Document Classification Logic
1️⃣ AI-Based Classification (Primary)

Extracted text is sent to Gemini Pro

Gemini analyzes keywords, patterns, and document structure

Returns document type:

PAN Card

Driving License

Passport

2️⃣ Rule-Based Fallback (Secondary)

If Gemini Pro:

Fails

Returns low confidence

Is unavailable

Then the system checks hardcoded key patterns, such as:

Document	Keywords Used
PAN Card	INCOME TAX, Permanent Account Number, PAN
Driving License	Driving Licence, DL No, Transport Authority
Passport	Passport No, Republic of India, Nationality

If keywords match, the document is classified accordingly.

🧾 KYC Field Extraction

After classification, document-specific fields are extracted.

📌 PAN Card

Name

PAN Number

Date of Birth

📌 Driving License

Name

DL Number

Date of Birth

Validity Date

📌 Passport

Name

Passport Number

Nationality

Date of Birth

Date of Issue

Date of Expiry

Extraction is done using regex patterns and positional text analysis.

📤 Output Format

The final output is returned in structured JSON format:

{
  "document_type": "PAN Card",
  "name": "Rahul Sharma",
  "pan_number": "ABCDE1234F",
  "date_of_birth": "12-05-1998"
}

⚙️ Installation & Setup
1️⃣ Clone the Repository
git clone https://github.com/your-username/document-classifier.git
cd document-classifier

2️⃣ Install Dependencies
pip install -r requirements.txt

3️⃣ Run the Application
python main.py

📁 Project Structure
├── images/
├── ocr/
│   └── text_extraction.py
├── classification/
│   ├── gemini_classifier.py
│   └── rule_based_classifier.py
├── extraction/
│   └── kyc_extractor.py
├── main.py
├── requirements.txt
└── README.md

🎯 Use Cases

Digital KYC automation

Banking & fintech onboarding

Government document verification

Identity validation systems

🔮 Future Enhancements

Confidence scoring for classification

Support for Aadhaar Card

Multilingual OCR support

Model fine-tuning for higher accuracy

REST API / Web Interface integration
