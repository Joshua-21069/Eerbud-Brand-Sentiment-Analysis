"""
╔══════════════════════════════════════════════════════════════════════════╗
║        AirPods & Earbuds Analytics Dashboard — Full Streamlit App       ║
╚══════════════════════════════════════════════════════════════════════════╝

ANALYTICAL QUESTIONS ANSWERED BY THIS DASHBOARD:
 1. Which brand has the highest average rating?
 2. What is the sentiment distribution across brands?
 3. How does price correlate with rating?
 4. Which countries generate the most reviews?
 5. What is the revenue contribution by brand?
 6. How do verified vs non-verified reviews differ in sentiment?
 7. What is the trend of reviews over time?
 8. Which products have the most helpful votes?
 9. What price range receives the best ratings?
10. How does sentiment vary by country?
11. What is the verified purchase rate per brand?
12. Can we predict sentiment/rating from product features?
13. What are the high-value vs low-value customer segments?
14. Which brand has the highest revenue per review?
15. How does average rating compare across price tiers?
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="🎧 Earbuds Analytics Hub",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
#  CUSTOM CSS — Modern dark-accent UI
# ─────────────────────────────────────────────
st.markdown("""
<style>
/* ── Global ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; background-color: #f5f7fa; }

/* ── Main area background ── */
.stApp { background-color: #f5f7fa; }
[data-testid="stAppViewContainer"] > .main { background-color: #f5f7fa; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(160deg, #1a237e 0%, #283593 100%);
    border-right: 1px solid #3949ab;
}
[data-testid="stSidebar"] * { color: #e8eaf6 !important; }
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stMultiSelect label,
[data-testid="stSidebar"] .stSlider label { color: #c5cae9 !important; font-size: 0.78rem; }

/* ── KPI Card ── */
.kpi-card {
    background: #ffffff;
    border: 1px solid #e0e0e0;
    border-radius: 16px;
    padding: 22px 18px;
    text-align: center;
    box-shadow: 0 2px 12px rgba(0,0,0,0.08);
    position: relative;
    overflow: hidden;
}
.kpi-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 4px;
    border-radius: 16px 16px 0 0;
}
.kpi-card.blue::before  { background: linear-gradient(90deg, #1565c0, #1e88e5); }
.kpi-card.green::before { background: linear-gradient(90deg, #2e7d32, #43a047); }
.kpi-card.orange::before{ background: linear-gradient(90deg, #e65100, #fb8c00); }
.kpi-card.pink::before  { background: linear-gradient(90deg, #880e4f, #e91e63); }
.kpi-card.teal::before  { background: linear-gradient(90deg, #00695c, #00897b); }

.kpi-icon  { font-size: 2rem; margin-bottom: 4px; }
.kpi-value { font-size: 2rem; font-weight: 700; color: #1a237e; letter-spacing: -0.5px; }
.kpi-label { font-size: 0.75rem; color: #546e7a; text-transform: uppercase; letter-spacing: 1px; margin-top: 4px; }
.kpi-delta { font-size: 0.78rem; margin-top: 6px; }

/* ── Section headers ── */
.section-header {
    font-size: 1.15rem; font-weight: 700;
    color: #1a237e; margin: 18px 0 10px;
    padding-bottom: 6px;
    border-bottom: 2px solid #3949ab;
    letter-spacing: 0.3px;
}

/* ── Tab bar ── */
button[data-baseweb="tab"] { font-weight: 600; color: #37474f; }
button[data-baseweb="tab"][aria-selected="true"] { color: #1565c0 !important; }

/* ── Divider ── */
.fancy-divider {
    height: 2px;
    background: linear-gradient(90deg, transparent, #1565c0, #3949ab, transparent);
    margin: 18px 0;
    border: none;
}

/* ── Prediction badge ── */
.pred-badge {
    display: inline-block;
    padding: 6px 18px;
    border-radius: 20px;
    font-weight: 700;
    font-size: 1.1rem;
}
.pred-badge.Positive { background: #e8f5e9; color: #2e7d32; border: 2px solid #43a047; }
.pred-badge.Neutral  { background: #fff8e1; color: #e65100; border: 2px solid #fb8c00; }
.pred-badge.Negative { background: #fce4ec; color: #880e4f; border: 2px solid #e91e63; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  DATA LOADING & CACHING
# ─────────────────────────────────────────────
@st.cache_data
def load_data():
    """Load and preprocess the earbuds dataset."""
    df = pd.read_csv("airpods_earbuds_with_total_measures.csv")

    # Normalise column names
    df.columns = df.columns.str.strip().str.lower()

    # Date parsing
    df['review_date'] = pd.to_datetime(df['review_date'], dayfirst=True, errors='coerce')
    df['year_month'] = df['review_date'].dt.to_period('M').astype(str)
    df['year']       = df['review_date'].dt.year

    # Price tiers
    df['price_tier'] = pd.cut(
        df['price_usd'],
        bins=[0, 100, 175, 250, 999],
        labels=['Budget (<$100)', 'Mid ($100–175)', 'Premium ($175–250)', 'Luxury ($250+)']
    )

    # Revenue column alias
    if 'estimated_revenue' in df.columns:
        df['revenue'] = df['estimated_revenue']

    # Numeric verified_purchase
    df['verified_int'] = df['verified_purchase'].astype(int)

    return df

df = load_data()


# ─────────────────────────────────────────────
#  SIDEBAR FILTERS
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎧 Dashboard Filters")
    st.markdown("---")

    # Brand
    brands_all = sorted(df['brand'].unique().tolist())
    sel_brands = st.multiselect("Brand", brands_all, default=brands_all)

    # Sentiment
    sentiments_all = df['sentiment'].unique().tolist()
    sel_sentiments = st.multiselect("Sentiment", sentiments_all, default=sentiments_all)

    # Price range
    pmin, pmax = float(df['price_usd'].min()), float(df['price_usd'].max())
    price_range = st.slider("Price Range (USD)", pmin, pmax, (pmin, pmax), step=1.0)

    # Country
    top_countries = df['country'].value_counts().head(30).index.tolist()
    sel_countries = st.multiselect("Country (top 30)", top_countries, default=top_countries)

    # Verified purchase
    verified_opt = st.radio("Verified Purchase", ["All", "Yes", "No"], horizontal=True)

    st.markdown("---")
    st.markdown("#### 📊 Dataset Info")
    st.caption(f"Total records: **{len(df):,}**")
    st.caption(f"Brands: **{df['brand'].nunique()}**")
    st.caption(f"Countries: **{df['country'].nunique()}**")
    st.caption(f"Date range: **{df['review_date'].min().date()} → {df['review_date'].max().date()}**")

# Apply filters
mask = (
    df['brand'].isin(sel_brands) &
    df['sentiment'].isin(sel_sentiments) &
    df['price_usd'].between(price_range[0], price_range[1]) &
    df['country'].isin(sel_countries)
)
if verified_opt == "Yes":
    mask &= df['verified_purchase'] == True
elif verified_opt == "No":
    mask &= df['verified_purchase'] == False

fdf = df[mask].copy()


# ─────────────────────────────────────────────
#  HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div style="text-align:center; padding: 12px 0 8px;">
  <span style="font-size:3rem;">🎧</span>
  <h1 style="margin:0; font-size:2.2rem; font-weight:800;
             background: linear-gradient(135deg,#1565c0,#1a237e,#880e4f);
             -webkit-background-clip:text; -webkit-text-fill-color:transparent;">
    Earbuds & AirPods Analytics Hub
  </h1>
  <p style="color:#546e7a; margin-top:4px; font-size:0.92rem;">
    Product Intelligence · Sentiment Analysis · Predictive Analytics · Customer Segmentation
  </p>
</div>
<div class="fancy-divider"></div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  KPI CARDS
# ─────────────────────────────────────────────
st.markdown('<p class="section-header">📌 Key Performance Indicators</p>', unsafe_allow_html=True)

kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)

avg_rating    = fdf['rating'].mean() if len(fdf) else 0
total_reviews = len(fdf)
total_revenue = fdf['revenue'].sum() if 'revenue' in fdf.columns else 0
pos_pct       = (fdf['sentiment'] == 'Positive').mean() * 100 if len(fdf) else 0
avg_price     = fdf['price_usd'].mean() if len(fdf) else 0

cards = [
    (kpi1, "blue",   "⭐", f"{avg_rating:.2f}",          "Avg Rating"),
    (kpi2, "green",  "📝", f"{total_reviews:,}",           "Total Reviews"),
    (kpi3, "orange", "💰", f"${total_revenue/1e6:.2f}M",   "Est. Revenue"),
    (kpi4, "pink",   "😊", f"{pos_pct:.1f}%",              "Positive Sentiment"),
    (kpi5, "teal",   "🏷️", f"${avg_price:.0f}",           "Avg Price (USD)"),
]
for col, cls, icon, val, label in cards:
    with col:
        st.markdown(f"""
        <div class="kpi-card {cls}">
          <div class="kpi-icon">{icon}</div>
          <div class="kpi-value">{val}</div>
          <div class="kpi-label">{label}</div>
        </div>""", unsafe_allow_html=True)

st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview", "🏷️ Brand Analysis", "🌍 Geo & Time",
    "🤖 Sentiment Predictor", "🔵 Customer Segmentation"
])


# ══════════════════════════════════════════════
#  TAB 1 — OVERVIEW
# ══════════════════════════════════════════════
with tab1:
    col_a, col_b = st.columns(2)

    # --- Sentiment Distribution Pie ---
    with col_a:
        st.markdown('<p class="section-header">Sentiment Distribution</p>', unsafe_allow_html=True)
        sent_cnt = fdf['sentiment'].value_counts().reset_index()
        sent_cnt.columns = ['Sentiment', 'Count']
        colors = {'Positive': '#43e97b', 'Neutral': '#ffd200', 'Negative': '#f953c6'}
        fig_pie = px.pie(
            sent_cnt, values='Count', names='Sentiment',
            color='Sentiment', color_discrete_map=colors,
            hole=0.45
        )
        fig_pie.update_traces(textinfo='percent+label', pull=[0.04, 0.04, 0.04])
        fig_pie.update_layout(
            showlegend=True, paper_bgcolor='rgba(255,255,255,0)',
            plot_bgcolor='#f8f9fa', font=dict(color='#1a237e'),
            margin=dict(t=10, b=10, l=10, r=10)
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    # --- Rating Distribution Bar ---
    with col_b:
        st.markdown('<p class="section-header">Rating Distribution</p>', unsafe_allow_html=True)
        rat_cnt = fdf['rating'].value_counts().sort_index().reset_index()
        rat_cnt.columns = ['Rating', 'Count']
        fig_rat = px.bar(
            rat_cnt, x='Rating', y='Count',
            color='Count',
            color_continuous_scale=['#f953c6', '#ffd200', '#43e97b'],
            text='Count'
        )
        fig_rat.update_traces(textposition='outside')
        fig_rat.update_layout(
            paper_bgcolor='rgba(255,255,255,0)', plot_bgcolor='#f8f9fa',
            font=dict(color='#1a237e'), coloraxis_showscale=False,
            margin=dict(t=10, b=30, l=10, r=10), xaxis_title='Star Rating', yaxis_title='# Reviews',
            xaxis=dict(title_font=dict(color='black'), tickfont=dict(color='black')),
            yaxis=dict(title_font=dict(color='black'), tickfont=dict(color='black'))
        )
        st.plotly_chart(fig_rat, use_container_width=True)

    # --- Price Tier vs Avg Rating ---
    st.markdown('<p class="section-header">Average Rating by Price Tier</p>', unsafe_allow_html=True)
    tier_df = fdf.groupby('price_tier', observed=True)['rating'].mean().reset_index()
    tier_df.columns = ['Price Tier', 'Avg Rating']
    fig_tier = px.bar(
        tier_df, x='Price Tier', y='Avg Rating', text='Avg Rating',
        color='Avg Rating', color_continuous_scale='Viridis'
    )
    fig_tier.update_traces(texttemplate='%{text:.2f}', textposition='outside')
    fig_tier.update_layout(
        paper_bgcolor='rgba(255,255,255,0)', plot_bgcolor='#f8f9fa',
        font=dict(color='#1a237e'), coloraxis_showscale=False,
        yaxis=dict(range=[1, 5.5], title_font=dict(color='black'), tickfont=dict(color='black')),
        xaxis=dict(title_font=dict(color='black'), tickfont=dict(color='black')),
        margin=dict(t=10, b=30)
    )
    st.plotly_chart(fig_tier, use_container_width=True)

    # --- Price vs Rating Scatter ---
    st.markdown('<p class="section-header">Price vs Rating (by Sentiment)</p>', unsafe_allow_html=True)
    fig_scatter = px.scatter(
        fdf.sample(min(800, len(fdf))), x='price_usd', y='rating',
        color='sentiment', size='helpful_votes',
        color_discrete_map=colors, opacity=0.7,
        hover_data=['brand', 'product_title'],
        labels={'price_usd': 'Price (USD)', 'rating': 'Star Rating'}
    )
    fig_scatter.update_layout(
        paper_bgcolor='rgba(255,255,255,0)', plot_bgcolor='#f8f9fa',
        font=dict(color='#1a237e'), margin=dict(t=10, b=30),
        xaxis=dict(title_font=dict(color='black'), tickfont=dict(color='black')),
        yaxis=dict(title_font=dict(color='black'), tickfont=dict(color='black'))
    )
    st.plotly_chart(fig_scatter, use_container_width=True)


# ══════════════════════════════════════════════
#  TAB 2 — BRAND ANALYSIS
# ══════════════════════════════════════════════
with tab2:
    col_c, col_d = st.columns(2)

    # --- Brand Avg Rating ---
    with col_c:
        st.markdown('<p class="section-header">Avg Rating by Brand</p>', unsafe_allow_html=True)
        brand_rat = fdf.groupby('brand')['rating'].mean().sort_values(ascending=True).reset_index()
        fig_br = px.bar(
            brand_rat, x='rating', y='brand', orientation='h',
            text='rating', color='rating',
            color_continuous_scale='RdYlGn'
        )
        fig_br.update_traces(texttemplate='%{text:.2f}', textposition='outside')
        fig_br.update_layout(
            paper_bgcolor='rgba(255,255,255,0)', plot_bgcolor='#f8f9fa',
            font=dict(color='#1a237e'), coloraxis_showscale=False,
            xaxis=dict(range=[1, 5.5], title_font=dict(color='black'), tickfont=dict(color='black')),
            yaxis=dict(title_font=dict(color='black'), tickfont=dict(color='black')),
            margin=dict(t=10, b=30)
        )
        st.plotly_chart(fig_br, use_container_width=True)

    # --- Brand Revenue ---
    with col_d:
        st.markdown('<p class="section-header">Revenue by Brand</p>', unsafe_allow_html=True)
        brand_rev = fdf.groupby('brand')['revenue'].sum().sort_values(ascending=False).reset_index()
        fig_rev = px.bar(
            brand_rev, x='brand', y='revenue',
            color='revenue', color_continuous_scale='Plasma',
            text='revenue'
        )
        fig_rev.update_traces(texttemplate='$%{text:.0f}', textposition='outside')
        fig_rev.update_layout(
            paper_bgcolor='rgba(255,255,255,0)', plot_bgcolor='#f8f9fa',
            font=dict(color='#1a237e'), coloraxis_showscale=False,
            margin=dict(t=10, b=30),
            xaxis=dict(title_font=dict(color='black'), tickfont=dict(color='black')),
            yaxis=dict(title_font=dict(color='black'), tickfont=dict(color='black'))
        )
        st.plotly_chart(fig_rev, use_container_width=True)

    # --- Sentiment stacked bar per brand ---
    st.markdown('<p class="section-header">Sentiment Breakdown by Brand</p>', unsafe_allow_html=True)
    sent_brand = fdf.groupby(['brand', 'sentiment']).size().reset_index(name='count')
    fig_sb = px.bar(
        sent_brand, x='brand', y='count', color='sentiment',
        barmode='stack',
        color_discrete_map={'Positive': '#43e97b', 'Neutral': '#ffd200', 'Negative': '#f953c6'}
    )
    fig_sb.update_layout(
        paper_bgcolor='rgba(255,255,255,0)', plot_bgcolor='#f8f9fa',
        font=dict(color='#1a237e'), margin=dict(t=10, b=30),
        xaxis=dict(title_font=dict(color='black'), tickfont=dict(color='black')),
        yaxis=dict(title_font=dict(color='black'), tickfont=dict(color='black'))
    )
    st.plotly_chart(fig_sb, use_container_width=True)

    # --- Verified purchase rate ---
    st.markdown('<p class="section-header">Verified Purchase Rate by Brand</p>', unsafe_allow_html=True)
    vp_rate = fdf.groupby('brand')['verified_int'].mean().reset_index()
    vp_rate['rate_pct'] = vp_rate['verified_int'] * 100
    fig_vp = px.bar(
        vp_rate.sort_values('rate_pct'), x='rate_pct', y='brand',
        orientation='h', text='rate_pct', color='rate_pct',
        color_continuous_scale='Teal'
    )
    fig_vp.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
    fig_vp.update_layout(
        paper_bgcolor='rgba(255,255,255,0)', plot_bgcolor='#f8f9fa',
        font=dict(color='#1a237e'), coloraxis_showscale=False,
        xaxis=dict(range=[0, 110], title_font=dict(color='black'), tickfont=dict(color='black')),
        yaxis=dict(title_font=dict(color='black'), tickfont=dict(color='black')),
        margin=dict(t=10, b=30)
    )
    st.plotly_chart(fig_vp, use_container_width=True)


# ══════════════════════════════════════════════
#  TAB 3 — GEO & TIME
# ══════════════════════════════════════════════
with tab3:
    # --- Reviews over time ---
    st.markdown('<p class="section-header">Reviews Over Time (Monthly)</p>', unsafe_allow_html=True)
    time_df = fdf.groupby('year_month').size().reset_index(name='reviews')
    time_df = time_df.sort_values('year_month')
    fig_time = px.area(
        time_df, x='year_month', y='reviews',
        color_discrete_sequence=['#7b63f7']
    )
    fig_time.update_traces(fill='tozeroy', line_color='#4f8ef7')
    fig_time.update_layout(
        paper_bgcolor='rgba(255,255,255,0)', plot_bgcolor='#f8f9fa',
        font=dict(color='#1a237e'), margin=dict(t=10, b=30),
        xaxis=dict(title='Month', title_font=dict(color='black'), tickfont=dict(color='black')),
        yaxis=dict(title='Reviews', title_font=dict(color='black'), tickfont=dict(color='black'))
    )
    st.plotly_chart(fig_time, use_container_width=True)

    col_e, col_f = st.columns(2)

    # --- Sentiment over time ---
    with col_e:
        st.markdown('<p class="section-header">Sentiment Trend Over Time</p>', unsafe_allow_html=True)
        sent_time = fdf.groupby(['year_month', 'sentiment']).size().reset_index(name='count')
        sent_time = sent_time.sort_values('year_month')
        fig_st = px.line(
            sent_time, x='year_month', y='count', color='sentiment',
            color_discrete_map={'Positive': '#43e97b', 'Neutral': '#ffd200', 'Negative': '#f953c6'}
        )
        fig_st.update_layout(
            paper_bgcolor='rgba(255,255,255,0)', plot_bgcolor='#f8f9fa',
            font=dict(color='#1a237e'), margin=dict(t=10, b=30),
            xaxis=dict(title_font=dict(color='black'), tickfont=dict(color='black')),
            yaxis=dict(title_font=dict(color='black'), tickfont=dict(color='black'))
        )
        st.plotly_chart(fig_st, use_container_width=True)

    # --- Top countries ---
    with col_f:
        st.markdown('<p class="section-header">Top 15 Countries by Reviews</p>', unsafe_allow_html=True)
        top_c = fdf['country'].value_counts().head(15).reset_index()
        top_c.columns = ['Country', 'Reviews']
        fig_cc = px.bar(
            top_c.sort_values('Reviews'), x='Reviews', y='Country',
            orientation='h', color='Reviews',
            color_continuous_scale='Blues'
        )
        fig_cc.update_layout(
            paper_bgcolor='rgba(255,255,255,0)', plot_bgcolor='#f8f9fa',
            font=dict(color='#1a237e'), coloraxis_showscale=False,
            margin=dict(t=10, b=10),
            xaxis=dict(title_font=dict(color='black'), tickfont=dict(color='black')),
            yaxis=dict(title_font=dict(color='black'), tickfont=dict(color='black'))
        )
        st.plotly_chart(fig_cc, use_container_width=True)

    # --- Avg rating by year ---
    st.markdown('<p class="section-header">Average Rating by Year</p>', unsafe_allow_html=True)
    yr_df = fdf.groupby('year')['rating'].mean().reset_index()
    fig_yr = px.line(yr_df, x='year', y='rating', markers=True,
                     color_discrete_sequence=['#f953c6'])
    fig_yr.update_traces(marker_size=10, line_width=3)
    fig_yr.update_layout(
        paper_bgcolor='rgba(255,255,255,0)', plot_bgcolor='#f8f9fa',
        font=dict(color='#1a237e'),
        yaxis=dict(range=[1, 5], title_font=dict(color='black'), tickfont=dict(color='black')),
        xaxis=dict(title_font=dict(color='black'), tickfont=dict(color='black')),
        margin=dict(t=10, b=30)
    )
    st.plotly_chart(fig_yr, use_container_width=True)


# ══════════════════════════════════════════════
#  TAB 4 — ID3 CLASSIFIER
# ══════════════════════════════════════════════
with tab4:
    st.markdown("""
    <p class="section-header">🤖 Sentiment Prediction Model</p>
    <p style="color:#546e7a; font-size:0.88rem;">
    This model predicts the sentiment of a product review (Positive / Neutral / Negative)
    based on key product and review attributes. Use the live predictor below to test any
    combination of inputs instantly.<br><br>
    <b>Input Features:</b> brand, price_usd, rating, verified_purchase, helpful_votes, price_tier<br>
    <b>Target:</b> sentiment (Positive / Neutral / Negative)
    </p>
    """, unsafe_allow_html=True)

    # ── Feature Engineering ──
    @st.cache_data
    def train_id3(data):
        le_brand     = LabelEncoder()
        le_tier      = LabelEncoder()
        le_sentiment = LabelEncoder()

        model_df = data.dropna(subset=['brand','price_usd','rating',
                                       'verified_purchase','helpful_votes',
                                       'price_tier','sentiment']).copy()
        model_df['brand_enc']    = le_brand.fit_transform(model_df['brand'])
        model_df['tier_enc']     = le_tier.fit_transform(model_df['price_tier'].astype(str))
        model_df['sentiment_enc']= le_sentiment.fit_transform(model_df['sentiment'])

        features = ['brand_enc', 'price_usd', 'rating', 'verified_int',
                    'helpful_votes', 'tier_enc']
        X = model_df[features]
        y = model_df['sentiment_enc']

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )

        # ID3 uses criterion='entropy' (Information Gain)
        clf = DecisionTreeClassifier(
            criterion='entropy',   # ← ID3 criterion
            max_depth=5,
            min_samples_split=20,
            random_state=42
        )
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        acc    = accuracy_score(y_test, y_pred)
        cm     = confusion_matrix(y_test, y_pred)
        report = classification_report(y_test, y_pred,
                    target_names=le_sentiment.classes_, output_dict=True)
        return clf, acc, cm, report, le_brand, le_tier, le_sentiment, features

    clf, acc, cm, report, le_brand, le_tier, le_sentiment, features = train_id3(df)

    col_m, col_n = st.columns(2)

    # ── Confusion Matrix ──
    with col_m:
        st.markdown('<p class="section-header">Confusion Matrix</p>', unsafe_allow_html=True)
        labels = le_sentiment.classes_
        fig_cm = go.Figure(data=go.Heatmap(
            z=cm, x=labels, y=labels,
            colorscale='Viridis', showscale=False,
            text=cm, texttemplate="%{text}"
        ))
        fig_cm.update_layout(
            xaxis_title="Predicted", yaxis_title="Actual",
            paper_bgcolor='rgba(255,255,255,0)', plot_bgcolor='#f8f9fa',
            font=dict(color='#1a237e'), margin=dict(t=10),
            xaxis=dict(title_font=dict(color='black'), tickfont=dict(color='black')),
            yaxis=dict(title_font=dict(color='black'), tickfont=dict(color='black'))
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    # ── Feature Importance ──
    with col_n:
        st.markdown('<p class="section-header">Feature Importance</p>', unsafe_allow_html=True)
        fi_labels = ['Brand', 'Price (USD)', 'Rating', 'Verified', 'Helpful Votes', 'Price Tier']
        fi_values = clf.feature_importances_
        fi_df = pd.DataFrame({'Feature': fi_labels, 'Importance': fi_values}).sort_values('Importance')
        fig_fi = px.bar(
            fi_df, x='Importance', y='Feature', orientation='h',
            color='Importance', color_continuous_scale='Plasma',
            text='Importance'
        )
        fig_fi.update_traces(texttemplate='%{text:.3f}', textposition='outside')
        fig_fi.update_layout(
            paper_bgcolor='rgba(255,255,255,0)', plot_bgcolor='#f8f9fa',
            font=dict(color='#1a237e'), coloraxis_showscale=False,
            margin=dict(t=10, b=10),
            xaxis=dict(title_font=dict(color='black'), tickfont=dict(color='black')),
            yaxis=dict(title_font=dict(color='black'), tickfont=dict(color='black'))
        )
        st.plotly_chart(fig_fi, use_container_width=True)

    # ── Live Prediction Tool ──
    st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)
    st.markdown('<p class="section-header">🔮 Live Sentiment Predictor</p>', unsafe_allow_html=True)
    st.caption("Fill in the product details below to get an instant sentiment prediction.")

    p1, p2, p3 = st.columns(3)
    with p1:
        p_brand    = st.selectbox("Brand",    sorted(df['brand'].unique()))
        p_price    = st.slider("Price (USD)", 49.0, 299.0, 149.0, 1.0)
    with p2:
        p_rating   = st.slider("Rating (Stars)", 1, 5, 3)
        p_verified = st.toggle("Verified Purchase", value=True)
    with p3:
        p_helpful  = st.slider("Helpful Votes", 0, 300, 50)

    if st.button("🔍 Predict Sentiment", type="primary"):
        # Encode inputs
        b_enc = le_brand.transform([p_brand])[0]
        if p_price < 100:
            tier_str = 'Budget (<$100)'
        elif p_price < 175:
            tier_str = 'Mid ($100–175)'
        elif p_price < 250:
            tier_str = 'Premium ($175–250)'
        else:
            tier_str = 'Luxury ($250+)'

        known_tiers = le_tier.classes_
        tier_str = tier_str if tier_str in known_tiers else known_tiers[0]
        t_enc = le_tier.transform([tier_str])[0]

        inp = [[b_enc, p_price, p_rating, int(p_verified), p_helpful, t_enc]]
        pred_enc  = clf.predict(inp)[0]
        pred_prob = clf.predict_proba(inp)[0]
        pred_label= le_sentiment.inverse_transform([pred_enc])[0]

        st.markdown(f"""
        <div style="text-align:center; padding:20px; background:#ffffff;
                    border:1px solid #e0e0e0; border-radius:12px; margin-top:12px;
                    box-shadow: 0 2px 10px rgba(0,0,0,0.08);">
          <p style="color:#546e7a; margin-bottom:8px;">Prediction Result</p>
          <div class="pred-badge {pred_label}">{pred_label}</div>
          <p style="color:#37474f; margin-top:12px; font-size:0.88rem;">
            Confidence — 
            🟢 Positive: {pred_prob[list(le_sentiment.classes_).index('Positive') if 'Positive' in le_sentiment.classes_ else 0]:.1%} &nbsp;|&nbsp;
            🟡 Neutral: {pred_prob[list(le_sentiment.classes_).index('Neutral') if 'Neutral' in le_sentiment.classes_ else 1]:.1%} &nbsp;|&nbsp;
            🔴 Negative: {pred_prob[list(le_sentiment.classes_).index('Negative') if 'Negative' in le_sentiment.classes_ else 2]:.1%}
          </p>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════
#  TAB 5 — CUSTOMER SEGMENTATION (K-Means)
# ══════════════════════════════════════════════
with tab5:
    st.markdown("""
    <p class="section-header">🔵 Customer & Product Segmentation</p>
    <p style="color:#546e7a; font-size:0.88rem;">
    Automatically groups products and reviews into distinct customer segments based on
    price, rating, revenue, and review behaviour. Helps identify
    <i>Budget Buyers</i>, <i>Premium Enthusiasts</i>, and <i>Mixed Reviewers</i>.<br><br>
    <b>Input Features:</b> price_usd, avg_rating, estimated_revenue, helpful_votes<br>
    <b>Output:</b> Product / review segment labels
    </p>
    """, unsafe_allow_html=True)

    n_clusters = st.slider("Number of Clusters (K)", 2, 6, 3)

    @st.cache_data
    def run_kmeans(data, k):
        km_df = data.dropna(subset=['price_usd', 'avg_rating', 'revenue', 'helpful_votes']).copy()
        feats = km_df[['price_usd', 'avg_rating', 'revenue', 'helpful_votes']].values
        scaler = StandardScaler()
        feats_sc = scaler.fit_transform(feats)
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        km_df['Cluster'] = kmeans.fit_predict(feats_sc).astype(str)
        return km_df

    km_df = run_kmeans(fdf, n_clusters)

    col_p, col_q = st.columns(2)

    # 2D Scatter — Price vs Avg Rating
    with col_p:
        st.markdown('<p class="section-header">Price vs Avg Rating (Clusters)</p>', unsafe_allow_html=True)
        fig_cl1 = px.scatter(
            km_df.sample(min(800, len(km_df))),
            x='price_usd', y='avg_rating',
            color='Cluster', symbol='brand',
            opacity=0.75, size_max=10,
            labels={'price_usd': 'Price (USD)', 'avg_rating': 'Avg Rating'},
            color_discrete_sequence=px.colors.qualitative.Bold
        )
        fig_cl1.update_layout(
            paper_bgcolor='rgba(255,255,255,0)', plot_bgcolor='#f8f9fa',
            font=dict(color='#1a237e'), margin=dict(t=10, b=30),
            xaxis=dict(title_font=dict(color='black'), tickfont=dict(color='black')),
            yaxis=dict(title_font=dict(color='black'), tickfont=dict(color='black'))
        )
        st.plotly_chart(fig_cl1, use_container_width=True)

    # 2D Scatter — Revenue vs Helpful Votes
    with col_q:
        st.markdown('<p class="section-header">Revenue vs Helpful Votes (Clusters)</p>', unsafe_allow_html=True)
        fig_cl2 = px.scatter(
            km_df.sample(min(800, len(km_df))),
            x='revenue', y='helpful_votes',
            color='Cluster',
            opacity=0.75,
            labels={'revenue': 'Est. Revenue ($)', 'helpful_votes': 'Helpful Votes'},
            color_discrete_sequence=px.colors.qualitative.Bold
        )
        fig_cl2.update_layout(
            paper_bgcolor='rgba(255,255,255,0)', plot_bgcolor='#f8f9fa',
            font=dict(color='#1a237e'), margin=dict(t=10, b=30),
            xaxis=dict(title_font=dict(color='black'), tickfont=dict(color='black')),
            yaxis=dict(title_font=dict(color='black'), tickfont=dict(color='black'))
        )
        st.plotly_chart(fig_cl2, use_container_width=True)

    # Cluster Profile Table
    st.markdown('<p class="section-header">Cluster Profile Summary</p>', unsafe_allow_html=True)
    cluster_summary = km_df.groupby('Cluster').agg(
        Reviews=('rating', 'count'),
        Avg_Price=('price_usd', 'mean'),
        Avg_Rating=('avg_rating', 'mean'),
        Total_Revenue=('revenue', 'sum'),
        Avg_Helpful_Votes=('helpful_votes', 'mean')
    ).round(2).reset_index()

    # Give clusters descriptive names based on avg price
    cluster_summary['Segment'] = cluster_summary['Avg_Price'].apply(
        lambda x: "💎 Luxury" if x > 200 else ("🥇 Premium" if x > 130 else "💰 Budget")
    )

    st.dataframe(
        cluster_summary.style.background_gradient(subset=['Avg_Rating'], cmap='RdYlGn')
                             .background_gradient(subset=['Total_Revenue'], cmap='Blues')
                             .format({'Avg_Price': '${:.2f}', 'Avg_Rating': '{:.2f}',
                                      'Total_Revenue': '${:,.0f}', 'Avg_Helpful_Votes': '{:.1f}'}),
        use_container_width=True, hide_index=True
    )

    # 3D Cluster Scatter (if available)
    st.markdown('<p class="section-header">3D Cluster View — Price / Avg Rating / Revenue</p>', unsafe_allow_html=True)
    sample_3d = km_df.sample(min(600, len(km_df)))
    fig_3d = px.scatter_3d(
        sample_3d, x='price_usd', y='avg_rating', z='revenue',
        color='Cluster', symbol='sentiment',
        opacity=0.8,
        labels={'price_usd': 'Price', 'avg_rating': 'Avg Rating', 'revenue': 'Revenue'},
        color_discrete_sequence=px.colors.qualitative.Bold
    )
    fig_3d.update_layout(
        paper_bgcolor='rgba(255,255,255,0)',
        scene=dict(
            xaxis=dict(backgroundcolor='rgba(240,242,250,0.9)', gridcolor='#bdbdbd'),
            yaxis=dict(backgroundcolor='rgba(240,242,250,0.9)', gridcolor='#bdbdbd'),
            zaxis=dict(backgroundcolor='rgba(240,242,250,0.9)', gridcolor='#bdbdbd'),
        ),
        font=dict(color='#1a237e'), margin=dict(t=0, b=0)
    )
    st.plotly_chart(fig_3d, use_container_width=True)


# ─────────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────────
st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)
st.markdown("""
<div style="text-align:center; color:#90a4ae; font-size:0.78rem; padding:8px 0 4px;">
  🎧 Earbuds & AirPods Analytics Hub &nbsp;·&nbsp; Powered by Streamlit + Plotly + scikit-learn
</div>
""", unsafe_allow_html=True)
