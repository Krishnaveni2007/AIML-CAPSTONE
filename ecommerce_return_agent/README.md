# 🔍 E-commerce Return Analysis Agent

Analyze product reviews to discover **why customers return products** — powered by VADER sentiment analysis and keyword-based issue classification.

---

## 📦 What's Inside

```
ecommerce_return_agent/
├── app.py               ← Main Streamlit application
├── requirements.txt     ← Python dependencies
├── sample_reviews.txt   ← 15 ready-to-use sample reviews
└── README.md            ← This file
```

---

## ⚙️ Step-by-Step Setup

### Step 1 — Make sure Python is installed
```bash
python --version
# Should be Python 3.8 or higher
```

### Step 2 — (Optional but recommended) Create a virtual environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Mac / Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3 — Install all dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Run the app
```bash
streamlit run app.py
```

The app will automatically open in your browser at `http://localhost:8501`

---

## 🚀 How to Use

1. **Paste reviews** into the text box (separate each review with a blank line)
   OR click **"📂 Load Sample Reviews"** to see it in action instantly

2. Click **"🔍 Analyze Reviews"**

3. See:
   - Sentiment breakdown (Negative / Neutral / Positive)
   - Issue distribution with a bar chart
   - Percentage summary (e.g., "40% Size Issue · 30% Quality Issue")
   - Actionable suggestions for top issues
   - Individual review cards with sentiment scores

4. **Download results** as CSV for further analysis

---

## 📊 Issue Categories Detected

| Category | Keywords Checked |
|---|---|
| 📏 Size Issue | size, fit, small, large, tight, loose, narrow, wide |
| 💔 Quality Issue | quality, bad, poor, cheap, broke, broken, flimsy, damaged |
| 🚚 Delivery Issue | late, delay, delivery, slow, shipping, weeks |
| 🎨 Product Mismatch | different, color, not same, wrong, not as described, fake |
| 💰 Pricing Issue | expensive, overpriced, not worth, waste of money, costly |
| 🔧 Functionality | doesn't work, not working, broken, stopped, malfunction |

---

## 🧪 Sample Input → Expected Output

**Input (paste these 3 reviews):**
```
The size is completely wrong! Way too small for a medium.

Terrible quality, the material is cheap and broke after 2 days.

Delivery was extremely late. Waited 3 weeks with no updates.
```

**Expected Output:**
```
📏 Size Issue     — 33.3%
💔 Quality Issue  — 33.3%
🚚 Delivery Issue — 33.3%

Suggestion: Add a detailed size chart with measurements...
```

---

## 🎛️ Sidebar Settings

- **Negative sentiment cutoff** — Adjust how strictly "negative" is defined (-0.05 default)
- **Focus only on Negative reviews** — Toggle to include Neutral reviews in analysis
- **Show individual review cards** — Toggle detailed per-review view

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| `Streamlit` | Web UI |
| `vaderSentiment` | Sentiment scoring |
| `pandas` | Data manipulation |
| `matplotlib` | Bar chart visualization |

---

## 📝 Notes

- Works best with **5–50 reviews**
- Reviews can be in any language but VADER is optimized for **English**
- No internet connection needed after install
- Export results as CSV using the download button

---

*Built for beginners. No complex APIs. No scraping. Just paste → analyze → improve.*
