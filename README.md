# ParentBridges AI

## 1. Project Overview

**ParentBridges AI** is a private, offline desktop application **prototype** that reads exported co-parenting messages (from PDFs, spreadsheets, or plain text files), automatically labels what each message is about, measures its emotional tone, and highlights high-conflict (**Hostility**) messages. It organizes everything into clean black-and-white charts, filterable message tables, and printable PDF reports designed for calm, objective review by parents, mediators, or family law professionals. Because everything runs **100% locally on your own computer**, your sensitive family messages are never uploaded to the cloud or shared with third parties.

### Upcoming Enhancements

> **Note:** This project is currently a prototype and does not yet support parsing real exports or communications from AppClose, OurFamilyWizard, or other co-parenting applications.

#### Planned Roadmap
* **Co-Parenting App Data Ingestion:** Add support for parsing exported logs and message threads from platforms like **AppClose** and **OurFamilyWizard**.
* **Synthetic Data Generation & Schema Mapping:** To build reliable parsers without compromising real user privacy, the next development phase involves setting up two test accounts on AppClose and exchanging synthetic messages between them. This will provide an accurate reference dataset to map the platform's exact export formatting, timestamps, and metadata structures.
* **Multi-Platform Parser Support:** Expand the ingestion pipeline to accommodate varying export formats (e.g., PDF, CSV, plain text) across different co-parenting tools.

---

## 2. How to Set Up and Run the App

### What Free Software You Need First

Before running the app, you need one free program installed on your computer:

- **Python (version 3.10, 3.11, or 3.12):** Python is the free software engine that runs this application. Think of it like Microsoft Word for `.docx` files—your computer needs Python installed so it knows how to run `.py` files.
- **A modern web browser** (such as Chrome, Edge, Safari, or Firefox): The app opens as a private local page inside your web browser—even when you are disconnected from the internet.

> **Important Note About First-Time Setup:** The app uses two free, open-source AI language models to read message tone and topics. You will need an internet connection **once** during setup to download the required packages and save those two models to your computer. After that one-time setup, the app runs completely offline.

---

### Step-by-Step Setup: Windows

1. **Install Python:**
   - Go to [https://www.python.org/downloads/](https://www.python.org/downloads/) and click the yellow **Download Python** button.
   - Double-click the downloaded installer.
   - **Very important:** At the bottom of the first installer screen, check the box that says **"Add python.exe to PATH"**, then click **Install Now**.
2. **Place the project folder on your Desktop:**
   - Unzip the downloaded `coparenting_nlp_refactored.zip` file so you have a folder named `coparenting_nlp` on your Desktop.
3. **Open Command Prompt:**
   - Press the **Windows key** on your keyboard, type `cmd`, and press **Enter** to open the black Command Prompt window.
4. **Move into the project folder:**
   - Copy and paste the command below into Command Prompt, then press **Enter**:
     ```bat
     cd Desktop\coparenting_nlp
     ```
5. **Create a clean workspace and install the required tools (one-time setup):**
   - Run each of these commands one at a time (wait for each one to finish before running the next):
     ```bat
     python -m venv venv
     venv\Scripts\activate
     pip install -r requirements.txt
     ```
   *(This downloads the helper libraries listed in `requirements.txt` and may take 2–5 minutes.)*
6. **Download the two offline AI models to your computer (one-time setup):**
   ```bat
   python -c "from sentence_transformers import SentenceTransformer; from transformers import AutoTokenizer, AutoModelForSequenceClassification; SentenceTransformer('BAAI/bge-base-en-v1.5'); AutoTokenizer.from_pretrained('cardiffnlp/twitter-roberta-base-sentiment-latest'); AutoModelForSequenceClassification.from_pretrained('cardiffnlp/twitter-roberta-base-sentiment-latest'); print('Models saved locally!')"
   ```
7. **Start the app:**
   ```bat
   python main.py
   ```

*(Next time you want to use the app, simply open Command Prompt and run `cd Desktop\coparenting_nlp`, then `venv\Scripts\activate`, then `python main.py`.)*

---

### Step-by-Step Setup: Mac (macOS)

1. **Install Python:**
   - Go to [https://www.python.org/downloads/](https://www.python.org/downloads/), download the macOS installer, double-click it, and follow the prompts to finish installing.
2. **Place the project folder on your Desktop:**
   - Double-click `coparenting_nlp_refactored.zip` so you have a folder named `coparenting_nlp` on your Desktop.
3. **Open Terminal:**
   - Press **Command (⌘) + Space**, type `Terminal`, and press **Enter**.
4. **Move into the project folder:**
   - Copy and paste the command below into Terminal and press **Enter**:
     ```bash
     cd ~/Desktop/coparenting_nlp
     ```
5. **Create a clean workspace and install the required tools (one-time setup):**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```
6. **Download the two offline AI models to your computer (one-time setup):**
   ```bash
   python3 -c "from sentence_transformers import SentenceTransformer; from transformers import AutoTokenizer, AutoModelForSequenceClassification; SentenceTransformer('BAAI/bge-base-en-v1.5'); AutoTokenizer.from_pretrained('cardiffnlp/twitter-roberta-base-sentiment-latest'); AutoModelForSequenceClassification.from_pretrained('cardiffnlp/twitter-roberta-base-sentiment-latest'); print('Models saved locally!')"
   ```
7. **Start the app:**
   ```bash
   python3 main.py
   ```

*(Next time you want to use the app, open Terminal and run `cd ~/Desktop/coparenting_nlp`, then `source venv/bin/activate`, then `python3 main.py`.)*

---

### Step-by-Step Setup: Linux (Ubuntu / Debian)

1. **Ensure Python and virtual environment tools are installed:**
   - Open your **Terminal** app (`Ctrl + Alt + T`) and run:
     ```bash
     sudo apt-get update && sudo apt-get install -y python3 python3-venv python3-pip
     ```
2. **Place the project folder on your Desktop** (unzip `coparenting_nlp_refactored.zip` into `~/Desktop/coparenting_nlp`), then move into it:
   ```bash
   cd ~/Desktop/coparenting_nlp
   ```
3. **Create a clean workspace and install the required tools (one-time setup):**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```
4. **Download the two offline AI models to your computer (one-time setup):**
   ```bash
   python3 -c "from sentence_transformers import SentenceTransformer; from transformers import AutoTokenizer, AutoModelForSequenceClassification; SentenceTransformer('BAAI/bge-base-en-v1.5'); AutoTokenizer.from_pretrained('cardiffnlp/twitter-roberta-base-sentiment-latest'); AutoModelForSequenceClassification.from_pretrained('cardiffnlp/twitter-roberta-base-sentiment-latest'); print('Models saved locally!')"
   ```
5. **Start the app:**
   ```bash
   python3 main.py
   ```

---

### How to Verify the App Is Running Properly

1. In your Terminal or Command Prompt window, you will see a line that says:
   ```text
   Running on local URL:  http://127.0.0.1:7860
   ```
   *(The `127.0.0.1` address means "this computer only"—nobody else can see or access it.)*
2. Open your web browser and type `http://127.0.0.1:7860` into the address bar, then press **Enter**.
3. You should see the clean black-and-white **ParentBridges AI** screen with an upload box and a dark **Run Analysis** button.
4. Keep the Terminal / Command Prompt window open while you use the app. When you are completely finished, go back to that window and press `Ctrl + C` (or simply close the window) to shut the app down.

---

## 3. User Interface (UI) Guide

> **Display Tip — Turn Off Browser Dark Mode:** This application is designed with a clean black, white, and neutral gray document layout made for calm reading and printing. **It works best when Dark Mode is turned off in your web browser** (and in any dark-mode browser extensions), so all text, tables, and grayscale charts remain crisp and easy to read.

### Top Bar: Uploading Your Messages

- **Upload Message Export (`.pdf`, `.csv`, or `.txt`):** Click inside this box (or drag and drop a file onto it) to upload your co-parenting message export. You can upload PDFs directly (such as exports from OurFamilyWizard, TalkingParents, or AppClose), spreadsheet `.csv` files, or plain `.txt` message logs. Whenever you upload a file here, the app will always analyze your uploaded file.
- **Use sample local dataset (`categorized_messages.csv`):** A checkbox (unchecked by default). If you want to test the app right away without uploading your own messages, check this box and click **Run Analysis**. If you upload a file later, this box automatically unchecks itself.
- **Run Analysis** *(dark button)*: Click this button after uploading your file (and filling in any optional names) to start processing. Depending on the number of messages, analysis usually takes a few seconds to a minute on a standard computer.

### Participant & Privacy Fields (Directly Below the Upload Box)

These three optional boxes help the app label each parent accurately and protect your children's privacy:

- **Parent A Name (optional):** Enter the real name of the parent you want labeled **Parent A**. You can include nicknames separated by commas (for example: `Sarah Jenkins, Sarah`). This guarantees that Parent A and Parent B are never accidentally swapped.
- **Parent B Name (optional):** Enter the real name of the parent you want labeled **Parent B** (for example: `David Jenkins, David`).
- **Child(ren)'s Name(s) to Redact (optional):** Enter your child's name (or multiple names separated by commas, like `Leo, Maya`). Every mention of those names—including possessives like `Leo's`—will automatically be replaced with `[CHILD]` (or `[CHILD]'s`) throughout the messages and reports.

### Analysis Settings (Expandable Menu)

Click **Analysis Settings** to open extra controls (it stays closed by default to keep the screen simple and uncluttered):

- **Topic Classification Mode:**
  - **Zero-Shot Semantic** *(default — recommended for everyday use)*: Automatically sorts messages into topics (`Hostility`, `Child Exchange/Parenting Time`, `Medical/Behavioral`, `Household Rules`, `Extracurriculars`, `Financial`, `Education`, or `Other`) using plain-English topic definitions—no pre-labeled examples needed.
  - **Few-Shot Cross-Validated:** An advanced option intended only for spreadsheets that already include manual category labels. This is still in development and may not work as desired.
- **Hostility Priority Override Threshold** *(slider, default `0.55`)*: Whenever a message contains hostility alongside another topic (like a medical appointment or child exchange), the app automatically makes **Hostility** the primary label so high-conflict behavior is clearly surfaced. Sliding this number **lower** (for example, `0.50`) makes the app more sensitive to hostility; sliding it **higher** (for example, `0.65`) requires stronger hostility wording before overriding the primary topic.
- **Anonymize parent names (`Parent A` / `Parent B`):** Checked by default. Replaces real parent names with neutral **Parent A** and **Parent B** labels across all tables, charts, and exports.
- **Redact PII (phone numbers, emails, addresses):** Unchecked by default. When checked, automatically masks phone numbers (`[REDACTED_PHONE]`), email addresses (`[REDACTED_EMAIL]`), Social Security numbers (`[REDACTED_SSN]`), and street addresses (`[REDACTED_ADDRESS]`).
- **Force local RoBERTa sentiment re-scoring:** Unchecked by default. If your uploaded file already contains sentiment scores, the app reuses them to save time; check this box if you want the app to re-calculate emotional tone from scratch.
- **Calculate Performance Metrics (requires ground-truth labels):** Unchecked by default. Leave this unchecked for normal everyday files. Check it only if you are testing accuracy on a spreadsheet that already contains pre-labeled `category_1` and `category_2` columns (results are saved separately to `outputs/evaluation_metrics.md` instead of cluttering the screen). If you check this box on a normal unlabeled file, the app will not crash—it will simply display a polite notice that no pre-defined ground-truth categories were found.
- **Additional Third-Party Names to Redact (comma-separated, optional):** Enter any other names you want hidden as `[REDACTED_NAME]`, such as teachers, doctors, or coaches (for example: `Mrs. Gable, Dr. Henderson, Coach Dan`).

### Status Banner

Right above the tabs, a light-gray status box tells you when analysis is complete, confirms the exact filename that was analyzed, shows how many messages were reviewed, shows how real names were mapped to **Parent A** / **Parent B**, and confirms where your saved files were written.

### The Three Result Tabs

#### 1. Communication Overview Tab
Gives you the big picture at a glance:
- **Participant Summary Table:** Shows each parent's total message count, how many messages were flagged as **Hostility**, the percentage of negative-tone messages, and their average sentiment score (from `-1.00` very negative to `+1.00` very positive).
- **Primary Topics by Parent:** A horizontal bar chart comparing how often each parent brings up each topic, with **Hostility** placed right at the top.
- **Topic Frequency Heatmap:** A black-and-white shaded grid showing how often each topic appears for each parent (counting both primary and secondary topics). Darker squares mean higher counts.
- **Sentiment Tone by Parent:** A stacked bar chart showing each parent's split of **Negative**, **Neutral**, and **Positive** messages.
- **Sentiment Over Time:** A line chart tracking how each parent's emotional tone rises and falls over the dates in your file.
- **Communication Timing — Parent A (Day of Week x Hour UTC)** and **Communication Timing — Parent B (Day of Week x Hour UTC):** Two separate shaded grids—one for Parent A and one for Parent B—showing which days of the week and hours of the day each parent sends messages. Both grids use the exact same shading scale so you can easily compare late-night, weekend, or high-frequency patterns side by side.

#### 2. Message Review Tab
Lets you read and filter individual messages:
- **Filter Controls:** Narrow the list using the **Parent** dropdown, **Topic** dropdown, **Tone** dropdown (`All`, `Negative`, `Neutral`, `Positive`), or check **Hostility Only** to view only high-conflict messages.
- **Categorized Messages Table:** Displays the **Date**, **Parent**, **Primary Topic**, **Secondary Topic**, **Tone**, whether the **Hostility Override** was triggered (`Yes`/`No`), the full **Message**, and an **Attribution** note explaining which key phrases in the message drove the topic label.

#### 3. Exported Reports Tab
Gives you one-click downloads of everything automatically saved inside the `outputs/` folder on your computer:
- **`visualizations_report.pdf`** — All six black-and-white charts plus a clean cover summary page bundled into a single printable PDF you can save, share, or print later.
- **`categorized_results.csv`** — A complete spreadsheet (opens in Excel, Numbers, or Google Sheets) containing every message alongside its assigned topics, scores, tone, and explanations.
- **`message_summary.md`** — A readable text summary of total messages and topic counts broken down by parent.
- **`explainability_report.md`** — A detailed audit report listing which specific phrases and topic rules triggered each message's classification.

---

## 4. Project File Structure

```text
ParentBridges AI/
├── main.py                  # Starts the app, displays the black-and-white web interface, and connects all steps together.
├── config.py                # Stores shared settings like folder paths, column names, offline safety flags, and the Hostility threshold.
├── parser.py                # Reads .pdf, .csv, and .txt files, extracts dates/times, maps Parent A/B accurately, and redacts child/personal info.
├── sentiment.py             # Runs the local AI tone analyzer (RoBERTa) to score each message as Negative, Neutral, or Positive.
├── categorizer.py           # Runs the local AI topic matcher (BGE) to assign primary/secondary topics and enforce Hostility priority rules.
├── explainability.py        # Identifies which specific phrases in each message drove the assigned topic and writes an explanation report.
├── visualizer.py            # Draws all black-and-white charts, per-parent timing heatmaps, and builds the printable visualizations PDF.
├── evaluator.py             # Checks model accuracy against pre-labeled spreadsheets (when requested) and exports written Markdown summaries.
├── categories.json          # Plain-English definitions of the 8 co-parenting topics (including Hostility) used to classify messages.
├── categorized_messages.csv # Built-in sample dataset of 68 example messages so you can test the app right away.
├── requirements.txt         # Simple list of the free Python helper libraries the app needs installed.
├── README.md                # This beginner-friendly setup and user guide.
└── outputs/                 # Created automatically when you run an analysis; holds your saved PDF, CSV, and Markdown reports.
└── sample_logs              # Sample message logs. sample_1 was labeled in categorized_messages.csv.
sample_1.pdf and sample_2.txt
```

---

## 5. Basic Troubleshooting

### Problem 1: "ModuleNotFoundError: No module named ..." (Missing Dependencies)
- **What it means:** One of the helper libraries isn't installed yet, or your virtual environment (`venv`) wasn't activated before running the app.
- **How to fix it:**
  1. Make sure you are inside the `coparenting_nlp` folder in Terminal or Command Prompt.
  2. Activate your virtual environment:
     - **Windows:** `venv\Scripts\activate`
     - **Mac / Linux:** `source venv/bin/activate`
  3. Re-run the install command:
     ```bash
     pip install -r requirements.txt
     ```
  4. Start the app again with `python main.py` (Windows) or `python3 main.py` (Mac/Linux).

### Problem 2: "Unable to load local embedding model" or "Unable to load local sentiment model"
- **What it means:** For your privacy, the app refuses to connect to the internet while running, so it expects the two free AI models to already be saved on your computer.
- **How to fix it:** Connect to the internet briefly and run the one-time model download command from Step 6 (Windows) / Step 6 (Mac) / Step 4 (Linux) above. Once you see `Models saved locally!`, you can disconnect from the internet and run `main.py` normally.

### Problem 3: "Cannot find empty port" or "Address already in use" (Port 7860 Error)
- **What it means:** Another copy of the app (or another program on your computer) is already using local port `7860`.
- **How to fix it:**
  - First, close any other open Terminal / Command Prompt windows that might still be running the app.
  - Or simply launch the app on a different local port number, such as `7861`:
    - **Windows:** `python main.py --port 7861`
    - **Mac / Linux:** `python3 main.py --port 7861`
  - Then open `http://127.0.0.1:7861` in your web browser.

### Problem 4: Text or Charts Look Hard to Read / Colors Look Inverted
- **What it means:** Your web browser (or a browser extension like Dark Reader) is forcing Dark Mode onto the page.
- **How to fix it:** Turn off **Dark Mode** in your browser settings (or pause your dark-mode extension for `127.0.0.1`) and refresh the page (`F5` on Windows or `Command + R` on Mac).

