"""
E-commerce Return Analysis Agent
=================================
This app analyzes product reviews to find why customers return products.
Uses VADER sentiment analysis + keyword-based issue detection.
"""

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import re
from collections import defaultdict

# ─────────────────────────────────────────
# PAGE CONFIG & CUSTOM STYLING
# ─────────────────────────────────────────
st.set_page_config(
    page_title="Return Analysis Agent",
    page_icon="🔍",
    layout="wide",
)

# Inject custom CSS to match exact style from images
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

/* Main background - dark theme */
.stApp {
    background-color: #0a0a0a !important;
}

.main {
    background-color: #0a0a0a !important;
    color: #ffffff !important;
}

/* Sidebar styling */
.css-1d391kg {
    background-color: #111111 !important;
    border-right: 1px solid #2a2a2a !important;
}

/* Hero title - orange gradient */
.hero-title {
    font-size: 2.6rem;
    font-weight: 700;
    background: linear-gradient(135deg, #ff6b35, #ff8c42, #ffa500);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.2rem;
    text-align: center;
}

.hero-sub {
    color: #9ca3af;
    font-size: 1rem;
    margin-bottom: 2rem;
    text-align: center;
}

/* Stat cards - dark gray */
.stat-card {
    background: #1a1a1a !important;
    border: 1px solid #333333 !important;
    border-radius: 12px;
    padding: 20px 24px;
    text-align: center;
    margin-bottom: 12px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.3);
}

.stat-number {
    font-size: 2.2rem;
    font-weight: 700;
    color: #ff6b35;
    font-family: 'JetBrains Mono', monospace;
}

.stat-label {
    font-size: 0.85rem;
    color: #9ca3af;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

/* Issue badges - colored pills */
.issue-badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 600;
    margin: 2px;
    font-family: 'JetBrains Mono', monospace;
    background: rgba(255, 255, 255, 0.1);
    border: 1px solid rgba(255, 255, 255, 0.2);
}

/* Summary box - dark gradient */
.summary-box {
    background: linear-gradient(135deg, #1a1a1a, #0f0f0f);
    border-left: 4px solid #ff6b35;
    border-radius: 10px;
    padding: 20px 24px;
    margin: 20px 0;
    color: #e5e7eb;
    font-size: 1.05rem;
    line-height: 1.7;
    border: 1px solid #2a2a2a;
}

/* Suggestion box - green tint */
.suggestion-box {
    background: #0a1f0a;
    border: 1px solid #166534;
    border-radius: 10px;
    padding: 18px 22px;
    margin: 12px 0;
    color: #bbf7d0;
}

/* Review cards - dark with colored borders */
.review-card {
    background: #1a1a1a !important;
    border: 1px solid #333333 !important;
    border-radius: 8px;
    padding: 14px 18px;
    margin-bottom: 10px;
    font-size: 0.92rem;
    color: #d1d5db;
    line-height: 1.6;
    box-shadow: 0 1px 4px rgba(0,0,0,0.2);
}

.sentiment-negative { 
    border-left: 3px solid #ef4444 !important; 
    background: #1a1515 !important;
}
.sentiment-neutral  { 
    border-left: 3px solid #6b7280 !important;
    background: #1a1a1a !important;
}
.sentiment-positive { 
    border-left: 3px solid #22c55e !important;
    background: #151a15 !important;
}

/* Section headers */
.section-header {
    font-size: 1.15rem;
    font-weight: 600;
    color: #ffffff;
    margin: 1.5rem 0 0.8rem;
    padding-bottom: 6px;
    border-bottom: 1px solid #333333;
}

/* Text areas and inputs */
.stTextArea textarea {
    background-color: #1a1a1a !important;
    border: 1px solid #333333 !important;
    color: #ffffff !important;
}

/* Buttons */
.stButton > button {
    background-color: #ff6b35 !important;
    border: none !important;
    color: white !important;
    font-weight: 600 !important;
}

.stButton > button:hover {
    background-color: #ff5722 !important;
}

/* Sidebar elements */
.css-1d391kg .element-container {
    background-color: #111111 !important;
    color: #ffffff !important;
}

/* Charts background */
.stPlot {
    background-color: #1a1a1a !important;
}

/* Footer */
.footer-note {
    color: #4b5563;
    font-size: 0.8rem;
    text-align: center;
    margin-top: 3rem;
}

/* Override streamlit default colors */
.css-1d391kg, .css-1d391kg * {
    color: #ffffff !important;
}

/* Streamlit elements */
.stSelectbox, .stSlider, .stCheckbox {
    background-color: #1a1a1a !important;
}

/* Expander */
.streamlit-expanderHeader {
    background-color: #1a1a1a !important;
    color: #ffffff !important;
}

.streamlit-expanderContent {
    background-color: #1a1a1a !important;
    color: #ffffff !important;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# HERO HEADER
# ─────────────────────────────────────────
st.markdown('<div class="hero-title">🔍 Return Analysis Agent</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Paste product reviews → get instant insight into why customers return products</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────
# CONSTANTS — Keyword map for issue detection
# ─────────────────────────────────────────
ISSUE_KEYWORDS = {
    "📏 Size Issue":        ["size", "fit", "small", "large", "tight", "loose", "too big", "too small", "narrow", "wide"],
    "💔 Quality Issue":     ["quality", "bad", "poor", "cheap", "broke", "broken", "flimsy", "thin", "rough", "damaged", "defective"],
    "🚚 Delivery Issue":    ["late", "delay", "delayed", "delivery", "slow", "shipping", "arrived late", "never came", "weeks"],
    "🎨 Product Mismatch":  ["different", "color", "colour", "not same", "wrong", "not as described", "misleading", "fake", "picture"],
    "💰 Pricing Issue":     ["expensive", "overpriced", "not worth", "waste of money", "costly", "pricey"],
    "🔧 Functionality":     ["doesn't work", "not working", "broken", "stopped", "malfunction", "error", "defect"],
}

SUGGESTIONS = {
    "📏 Size Issue":       "✅ Add a detailed size chart with measurements. Include customer fit reviews & 'fits true to size' tags.",
    "💔 Quality Issue":    "✅ Improve QC checks before shipping. Highlight material specs & durability info on product page.",
    "🚚 Delivery Issue":   "✅ Partner with faster logistics providers. Show realistic estimated delivery dates upfront.",
    "🎨 Product Mismatch": "✅ Use accurate product photos across lighting conditions. Add 360° view & video demos.",
    "💰 Pricing Issue":    "✅ Clearly communicate the value proposition. Offer comparison charts with competitors.",
    "🔧 Functionality":    "✅ Improve testing protocols. Provide setup videos & a clear troubleshooting guide in-box.",
}

ISSUE_COLORS = {
    "📏 Size Issue":       "#f97316",
    "💔 Quality Issue":    "#ef4444",
    "🚚 Delivery Issue":   "#3b82f6",
    "🎨 Product Mismatch": "#a855f7",
    "💰 Pricing Issue":    "#eab308",
    "🔧 Functionality":    "#06b6d4",
}

# ─────────────────────────────────────────
# CORE FUNCTIONS
# ─────────────────────────────────────────

@st.cache_resource
def load_analyzer():
    """Load VADER sentiment analyzer (cached so it loads only once)."""
    return SentimentIntensityAnalyzer()

def get_sentiment(text: str, analyzer) -> dict:
    """
    Run VADER sentiment on a single review.
    Returns: score dict + label (Negative / Neutral / Positive)
    """
    scores = analyzer.polarity_scores(text)
    compound = scores["compound"]
    if compound <= -0.05:
        label = "Negative"
    elif compound >= 0.05:
        label = "Positive"
    else:
        label = "Neutral"
    return {"scores": scores, "label": label, "compound": compound}

def detect_issues(text: str) -> list:
    """
    Check a review against every keyword group.
    Returns a list of issue labels found in the text.
    """
    text_lower = text.lower()
    found = []
    for issue, keywords in ISSUE_KEYWORDS.items():
        for kw in keywords:
            if kw in text_lower:
                found.append(issue)
                break          # Only count each issue once per review
    return found

def parse_reviews(raw_text: str) -> list:
    """
    Split big text blob into individual reviews.
    Reviews can be separated by blank lines OR numbered like '1.' / '1)'.
    """
    # Try splitting by double newline first
    chunks = [r.strip() for r in re.split(r"\n\s*\n", raw_text) if r.strip()]
    
    # If only one chunk, try splitting by numbered list pattern
    if len(chunks) == 1:
        chunks = [r.strip() for r in re.split(r"\n(?=\d+[\.\)])", raw_text) if r.strip()]
    
    # Clean up leading numbers like "1. " or "1) "
    cleaned = []
    for chunk in chunks:
        chunk = re.sub(r"^\d+[\.\)]\s*", "", chunk)
        if len(chunk) > 10:   # Ignore very short fragments
            cleaned.append(chunk)
    return cleaned

def analyze_reviews(reviews: list, analyzer):
    """
    Run sentiment + issue detection on each review.
    Returns a DataFrame with one row per review.
    """
    rows = []
    for rev in reviews:
        sentiment = get_sentiment(rev, analyzer)
        issues    = detect_issues(rev)
        rows.append({
            "review":    rev,
            "sentiment": sentiment["label"],
            "compound":  round(sentiment["compound"], 3),
            "issues":    issues,
        })
    return pd.DataFrame(rows)

def compute_issue_distribution(df: pd.DataFrame) -> pd.Series:
    """
    Count how many reviews mention each issue category.
    Only look at Negative + Neutral reviews (potential return drivers).
    """
    # Focus on non-positive reviews
    filtered = df[df["sentiment"] != "Positive"]
    
    issue_counts = defaultdict(int)
    for issue_list in filtered["issues"]:
        for issue in issue_list:
            issue_counts[issue] += 1
    
    if not issue_counts:
        # Fallback: use all reviews if no negatives found
        for issue_list in df["issues"]:
            for issue in issue_list:
                issue_counts[issue] += 1
    
    return pd.Series(issue_counts).sort_values(ascending=False)

def make_bar_chart(issue_series: pd.Series, total_flagged: int):
    """
    Draw a horizontal bar chart using matplotlib.
    Returns figure object.
    """
    fig, ax = plt.subplots(figsize=(8, max(3, len(issue_series) * 0.9)))
    fig.patch.set_facecolor("#0a0a0a")
    ax.set_facecolor("#1a1a1a")

    labels = issue_series.index.tolist()
    values = issue_series.values
    pcts   = [v / total_flagged * 100 if total_flagged else 0 for v in values]
    colors = [ISSUE_COLORS.get(lbl, "#6b7280") for lbl in labels]

    bars = ax.barh(labels, pcts, color=colors, height=0.55, zorder=3)

    # Add percentage labels inside bars
    for bar, pct in zip(bars, pcts):
        ax.text(
            bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
            f"{pct:.1f}%",
            va="center", ha="left",
            color="#ffffff", fontsize=11, fontweight="bold"
        )

    ax.set_xlabel("% of flagged reviews", color="#9ca3af", fontsize=10)
    ax.set_xlim(0, max(pcts) + 18)
    ax.tick_params(colors="#d1d5db", labelsize=10)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color="#333333", zorder=0)
    ax.set_title("Issue Distribution in Negative Reviews", color="#ffffff",
                 fontsize=13, fontweight="bold", pad=12)

    plt.tight_layout()
    return fig

# ─────────────────────────────────────────
# SAMPLE REVIEWS (shown as placeholder)
# ─────────────────────────────────────────
SAMPLE = """The size is completely wrong! I ordered a medium but it fits like an extra small. Very disappointed.

Terrible quality. The material feels cheap and it broke after just two days of use. Not worth the price at all.

Delivery was extremely late. My package arrived 3 weeks after the expected date with no explanation.

The color in the photo looked blue but what I received was clearly green. Totally different from what was shown.

Great product! Fits perfectly and arrived on time. Would definitely buy again.

Way too expensive for the poor quality you get. The stitching came undone in a week.

The shirt is nice but the size runs small. I should have ordered a large instead of medium.

It stopped working after a week. Complete malfunction. Very bad quality control.

Shipping was delayed twice. I had to wait a whole month. Extremely slow delivery service.

Not as described at all. The product looks nothing like the pictures. Very misleading listing."""


# ─────────────────────────────────────────
# MAIN INPUT AREA
# ─────────────────────────────────────────
col_left, col_right = st.columns([2, 1])

with col_left:
    st.markdown('<div class="section-header">📋 Paste Product Reviews</div>', unsafe_allow_html=True)
    st.caption("Separate reviews with a blank line OR number them (1. 2. etc.)")
    
    raw_input = st.text_area(
        label="Reviews Input",
        placeholder="Paste your customer reviews here...",
        height=280,
        label_visibility="collapsed"
    )

with col_right:
    pass

# ─────────────────────────────────────────
# ANALYZE BUTTON
# ─────────────────────────────────────────
st.markdown("")
analyze_clicked = st.button("🔍 Analyze Reviews", type="primary", use_container_width=True)

# ─────────────────────────────────────────
# ANALYSIS & OUTPUT
# ─────────────────────────────────────────
if analyze_clicked:
    
    if not raw_input.strip():
        st.warning("⚠️ Please paste some reviews first.")
        st.stop()
    
    # --- Parse ---
    reviews = parse_reviews(raw_input)
    
    if len(reviews) < 1:
        st.error("Could not parse any reviews. Please separate them with blank lines.")
        st.stop()
    
    # --- Analyze ---
    analyzer = load_analyzer()
    df = analyze_reviews(reviews, analyzer)
    
    n_total    = len(df)
    n_negative = len(df[df["sentiment"] == "Negative"])
    n_neutral  = len(df[df["sentiment"] == "Neutral"])
    n_positive = len(df[df["sentiment"] == "Positive"])
    
    issue_dist = compute_issue_distribution(df)
    total_flagged = issue_dist.sum() if not issue_dist.empty else 0
    
    # ─── TOP STATS ROW ───
    st.markdown("---")
    st.markdown('<div class="section-header">📊 Analysis Results</div>', unsafe_allow_html=True)
    
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="stat-card"><div class="stat-number">{n_total}</div><div class="stat-label">Total Reviews</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="stat-card"><div class="stat-number" style="color:#ef4444">{n_negative}</div><div class="stat-label">Negative</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="stat-card"><div class="stat-number" style="color:#6b7280">{n_neutral}</div><div class="stat-label">Neutral</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="stat-card"><div class="stat-number" style="color:#22c55e">{n_positive}</div><div class="stat-label">Positive</div></div>', unsafe_allow_html=True)
    
    # ─── ISSUE DISTRIBUTION ───
    if issue_dist.empty:
        st.info("ℹ️ No specific issue keywords detected. Try adding more reviews or check keyword list.")
    else:
        # Summary text
        summary_parts = []
        for issue, count in issue_dist.items():
            pct = count / total_flagged * 100
            summary_parts.append(f"{pct:.0f}% {issue}")
        summary_str = " · ".join(summary_parts)
        
        st.markdown(f'<div class="summary-box">📋 <strong>Issue Summary:</strong><br>{summary_str}</div>', unsafe_allow_html=True)
        
        # Two-column layout: chart + breakdown
        col_chart, col_detail = st.columns([3, 2])
        
        with col_chart:
            fig = make_bar_chart(issue_dist, total_flagged)
            st.pyplot(fig)
        
        with col_detail:
            st.markdown('<div class="section-header">🔢 Breakdown</div>', unsafe_allow_html=True)
            for issue, count in issue_dist.items():
                pct   = count / total_flagged * 100
                color = ISSUE_COLORS.get(issue, "#6b7280")
                st.markdown(
                    f'<div style="margin-bottom:10px;">'
                    f'<span style="color:{color}; font-weight:700; font-size:1.05rem;">{issue}</span><br>'
                    f'<span style="color:#9ca3af; font-size:0.85rem;">{count} review(s) · {pct:.1f}%</span>'
                    f'<div style="background:#333333; border-radius:6px; height:8px; margin-top:5px;">'
                    f'<div style="background:{color}; width:{pct:.1f}%; height:8px; border-radius:6px;"></div>'
                    f'</div></div>',
                    unsafe_allow_html=True
                )
        
        # ─── SUGGESTIONS ───
        st.markdown('<div class="section-header">💡 Actionable Suggestions</div>', unsafe_allow_html=True)
        top_issue = issue_dist.index[0]
        
        st.markdown(
            f'<div class="suggestion-box">'
            f'<strong>🎯 Top Problem: {top_issue}</strong><br><br>'
            f'{SUGGESTIONS.get(top_issue, "Review your product listing and customer feedback carefully.")}'
            f'</div>',
            unsafe_allow_html=True
        )
        
        # Show all suggestions for detected issues
        if len(issue_dist) > 1:
            with st.expander("📋 View suggestions for all detected issues"):
                for issue in issue_dist.index[1:]:
                    suggestion = SUGGESTIONS.get(issue, "")
                    if suggestion:
                        color = ISSUE_COLORS.get(issue, "#6b7280")
                        st.markdown(
                            f'<div style="border-left:3px solid {color}; padding:10px 14px; '
                            f'margin-bottom:10px; background:#1a1a1a; border-radius:0 8px 8px 0;">'
                            f'<strong style="color:{color};">{issue}</strong><br>'
                            f'<span style="color:#d1d5db; font-size:0.9rem;">{suggestion}</span>'
                            f'</div>',
                            unsafe_allow_html=True
                        )
    
    # ─── INDIVIDUAL REVIEW CARDS ───
    if True:
        st.markdown('<div class="section-header">📝 Individual Reviews</div>', unsafe_allow_html=True)
        
        for _, row in df.iterrows():
            sentiment_class = {
                "Negative": "sentiment-negative",
                "Neutral":  "sentiment-neutral",
                "Positive": "sentiment-positive",
            }.get(row["sentiment"], "")
            
            sentiment_emoji = {"Negative": "🔴", "Neutral": "🟡", "Positive": "🟢"}.get(row["sentiment"], "")
            
            issue_badges = "".join([
                f'<span class="issue-badge" style="background:{ISSUE_COLORS.get(i,"#374151")}; '
                f'color:{ISSUE_COLORS.get(i,"#9ca3af")}; border:1px solid {ISSUE_COLORS.get(i,"#374151")};">'
                f'{i}</span>'
                for i in row["issues"]
            ]) if row["issues"] else '<span style="color:#4b5563; font-size:0.8rem;">No issue detected</span>'
            
            st.markdown(
                f'<div class="review-card {sentiment_class}">'
                f'<div style="margin-bottom:6px;">{row["review"]}</div>'
                f'<div style="margin-top:8px;">'
                f'{sentiment_emoji} <span style="color:#9ca3af; font-size:0.8rem;">'
                f'{row["sentiment"]} (score: {row["compound"]})</span> &nbsp; {issue_badges}'
                f'</div></div>',
                unsafe_allow_html=True
            )
    
    # ─── DOWNLOAD CSV ───
    st.markdown("---")
    export_df = df.copy()
    export_df["issues"] = export_df["issues"].apply(lambda x: ", ".join(x))
    csv_data = export_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download Analysis as CSV",
        data=csv_data,
        file_name="return_analysis_results.csv",
        mime="text/csv",
        use_container_width=True
    )

# ─────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────
st.markdown(
    '<div class="footer-note">Built with Streamlit · VADER Sentiment · Keyword Classification · pandas · matplotlib</div>',
    unsafe_allow_html=True
)


                
