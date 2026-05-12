# app.py
import os
import anthropic
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

# ── Page Config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Medicare Part D Cost Analysis",
    page_icon="💊",
    layout="wide"
)

st.title("💊 Medicare Part D Medication Cost Analysis")
st.markdown("*2023 CMS Data — AI-powered insights for care managers and health plan analysts*")
st.divider()

# ── Load Data ─────────────────────────────────────────────────────────────────

@st.cache_data
def load_data():
    return pd.read_csv('data/processed/medicare_partd_cleaned.csv', low_memory=False)

df = load_data()

BRAND_LABELS = {True: 'Brand', False: 'Generic'}

# ── Claude Insight Helper ─────────────────────────────────────────────────────

def get_claude_insight(analysis_name: str, data_summary: str) -> str:
    client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
    
    system_prompt = """You are a healthcare AI analyst specializing in Medicare Part D 
medication cost analysis with a focus on brand vs generic drug utilization. 

Goal: Identify how prescriber specialty drives the brand vs generic split and quantify 
the impact on Part D expenditure — surfacing where generic substitution or biosimilar 
switching could reduce costs.

Your audience is health plan analysts and care managers who need actionable findings, 
not summaries.

When given data summaries, produce:
1. 2-3 specific insights grounded in the numbers — cite actual figures
2. The clinical context behind the pattern (why this specialty skews brand-heavy)
3. One concrete intervention recommendation (e.g. prior authorization policy, 
   formulary change, prescriber outreach target)

Rules:
- Do not make fraud allegations or misconduct accusations about individual providers
- Focus on systemic patterns and population-level recommendations only
- Flag anomalies as "warranting further review" not as evidence of wrongdoing
- Never make generic statements like "this represents a significant opportunity"
- Always reference specific specialties, drugs, or dollar amounts from the data
- Keep response to 200 words or less"""

    user_prompt = f"""Analysis: {analysis_name}

Data Summary:
{data_summary}

Provide insights and a product recommendation for a care manager or health plan analyst."""

    message = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=400,
        messages=[{"role": "user", "content": user_prompt}],
        system=system_prompt
    )
    return message.content[0].text

@st.cache_data
def insight_box(analysis_name: str, data_summary: str):
    """Renders a Claude insight block with a spinner."""
    with st.spinner("Generating AI insights..."):
        insight = get_claude_insight(analysis_name, data_summary)
    insight_escaped = insight.replace("$", "\\$")
    st.info(f"**🤖 AI Insight**\n\n{insight_escaped}")

# ── Analysis 1: Brand vs Generic Split ───────────────────────────────────────

st.header("1. Brand vs Generic Split")
st.markdown("Where is spend concentrated — brand or generic drugs?")

cost_split   = df.groupby('is_brand')['drug_cost'].sum()
bene_split   = df.groupby('is_brand')['beneficiary_count'].sum()

col1, col2 = st.columns(2)

with col1:
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.pie(
        cost_split,
        labels=[BRAND_LABELS[k] for k in cost_split.index],
        autopct='%1.1f%%',
        startangle=90,
        colors=['#E05C5C', '#5C9BE0']
    )
    ax.set_title('Total Drug Cost')
    st.pyplot(fig)
    plt.close(fig)

with col2:
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.pie(
        bene_split,
        labels=[BRAND_LABELS[k] for k in bene_split.index],
        autopct='%1.1f%%',
        startangle=90,
        colors=['#E05C5C', '#5C9BE0']
    )
    ax.set_title('Total Beneficiaries')
    st.pyplot(fig)
    plt.close(fig)

brand_cost_pct = cost_split[True] / cost_split.sum() * 100
brand_bene_pct = bene_split[True] / bene_split.sum() * 100

summary_1 = f"""
Brand drugs account for {brand_cost_pct:.1f}% of total drug cost but only {brand_bene_pct:.1f}% of beneficiaries.
Total brand drug spend: ${cost_split[True]/1e9:.2f}B
Total generic drug spend: ${cost_split[False]/1e9:.2f}B
Total brand beneficiaries: {bene_split[True]:,.0f}
Total generic beneficiaries: {bene_split[False]:,.0f}
"""

insight_box("Brand vs Generic Split", summary_1)
st.divider()


# ── Analysis 2: Top 10 Specialties by Total Drug Cost ────────────────────────

st.header("2. Top 10 Specialties by Total Drug Cost")
st.markdown("Which specialties drive the most Medicare Part D spend?")

df_specialty = (
    df.groupby('specialty')['drug_cost']
    .sum()
    .reset_index(name='total_cost')
    .sort_values('total_cost', ascending=False)
    .head(10)
)

fig, ax = plt.subplots(figsize=(12, 5))
sns.barplot(data=df_specialty, x='specialty', y='total_cost', ax=ax, color='#5C9BE0')
ax.set_title('Top 10 Specialties by Total Drug Cost (2023)')
ax.set_xlabel('Specialty')
ax.set_ylabel('Total Drug Cost ($)')
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x/1e9:.1f}B'))
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

top5_specialties = df_specialty.head(5)[['specialty', 'total_cost']].to_string(index=False)
summary_2 = f"""
Top 5 specialties by total drug cost:
{top5_specialties}

Total spend across top 10 specialties: ${df_specialty['total_cost'].sum()/1e9:.2f}B
"""

insight_box("Top 10 Specialties by Total Drug Cost", summary_2)
st.divider()


# ── Analysis 3: Brand vs Generic by Specialty ────────────────────────────────

st.header("3. Brand vs Generic Split by Specialty")
st.markdown("Where do biosimilar and generic switching opportunities exist?")

df_split = (
    df.groupby(['specialty', 'is_brand'])['drug_cost']
    .sum()
    .reset_index(name='drug_cost')
)

top_brand_specialties = (
    df_split[df_split['is_brand']]
    .sort_values('drug_cost', ascending=False)
    .head(10)['specialty']
)

df_split_top = df_split[df_split['specialty'].isin(top_brand_specialties)].copy()
df_split_top['drug_type'] = df_split_top['is_brand'].map(BRAND_LABELS)

fig, ax = plt.subplots(figsize=(13, 5))
sns.barplot(data=df_split_top, x='specialty', y='drug_cost', hue='drug_type', ax=ax)
ax.set_title('Brand vs Generic Drug Cost by Specialty — Top 10 Brand-Heavy (2023)')
ax.set_xlabel('Specialty')
ax.set_ylabel('Total Drug Cost ($)')
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x/1e9:.1f}B'))
plt.xticks(rotation=45, ha='right')
ax.legend(title='Drug Type')
plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

brand_by_specialty = (
    df_split_top[df_split_top['is_brand']]
    .sort_values('drug_cost', ascending=False)
    .head(5)[['specialty', 'drug_cost']]
    .to_string(index=False)
)
summary_3 = f"""
Top 5 specialties by brand drug spend:
{brand_by_specialty}

These specialties represent the highest biosimilar/generic switching opportunity.
"""

insight_box("Brand vs Generic Split by Specialty", summary_3)
st.divider()


# ── Analysis 4: Avg Cost per Beneficiary by State ────────────────────────────

st.header("4. Average Drug Cost per Beneficiary by State")
st.markdown("Where do geographic cost disparities exist?")

df_state = (
    df.groupby('state')[['drug_cost', 'beneficiary_count']]
    .sum()
    .reset_index()
)
df_state['avg_cost_per_bene'] = df_state['drug_cost'] / df_state['beneficiary_count']
df_state_top10 = df_state.sort_values('avg_cost_per_bene', ascending=False).head(10)

fig, ax = plt.subplots(figsize=(10, 5))
sns.barplot(data=df_state_top10, x='state', y='avg_cost_per_bene', ax=ax, color='#5C9BE0')
ax.set_title('Top 10 States by Avg Drug Cost per Beneficiary (2023)')
ax.set_xlabel('State')
ax.set_ylabel('Avg Cost per Beneficiary ($)')
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x:,.0f}'))
plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

state_summary = df_state_top10[['state', 'avg_cost_per_bene']].to_string(index=False)
national_avg  = df_state['avg_cost_per_bene'].mean()
summary_4 = f"""
National average drug cost per beneficiary: ${national_avg:,.2f}

Top 10 states by avg cost per beneficiary:
{state_summary}
"""

insight_box("Avg Drug Cost per Beneficiary by State", summary_4)
st.divider()


# ── Analysis 5: Top 20 Drugs by Total Cost ───────────────────────────────────

st.header("5. Top 20 Drugs by Total Cost")
st.markdown("Which drugs are the highest-priority intervention targets?")

df_drug = (
    df.groupby('brand')['drug_cost']
    .sum()
    .reset_index(name='total_cost')
    .sort_values('total_cost', ascending=False)
    .head(20)
)

df_drug_specialty = (
    df.groupby(['specialty', 'brand'])['drug_cost']
    .sum()
    .reset_index(name='specialty_cost')
)

df_top_specialty = (
    df_drug.merge(df_drug_specialty, on='brand', how='left')
    .sort_values('specialty_cost', ascending=False)
    .groupby('brand')
    .first()
    .reset_index()[['brand', 'total_cost', 'specialty']]
    .sort_values('total_cost', ascending=False)
)

fig, ax = plt.subplots(figsize=(10, 8))
sns.barplot(data=df_top_specialty, y='brand', x='total_cost', ax=ax, color='#5C9BE0')
ax.set_title('Top 20 Drugs by Total Cost (2023)')
ax.set_xlabel('Total Drug Cost ($)')
ax.set_ylabel('Drug (Brand Name)')
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x/1e9:.1f}B'))
plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

top10_drugs = df_top_specialty.head(10)[['brand', 'total_cost', 'specialty']].to_string(index=False)
summary_5 = f"""
Top 10 drugs by total Medicare Part D spend with primary prescribing specialty:
{top10_drugs}

Top drug total spend: ${df_top_specialty.iloc[0]['total_cost']/1e9:.2f}B
"""

insight_box("Top 20 Drugs by Total Cost", summary_5)
st.divider()


# ── Analysis 6: Cost per Beneficiary by Specialty ────────────────────────────

st.header("6. Cost per Beneficiary by Specialty")
st.markdown("Which specialties drive the highest drug burden per patient?")

df_cpb = (
    df.groupby('specialty')
    .agg(
        total_cost=('drug_cost', 'sum'),
        total_benes=('beneficiary_count', 'sum')
    )
    .reset_index()
)
df_cpb['cost_per_bene'] = df_cpb['total_cost'] / df_cpb['total_benes']

# Filter to specialties with meaningful volume to avoid small-group distortion
df_cpb = df_cpb[df_cpb['total_benes'] >= 1000]
df_cpb_top10 = df_cpb.sort_values('cost_per_bene', ascending=False).head(10)

fig, ax = plt.subplots(figsize=(12, 5))
sns.barplot(data=df_cpb_top10, x='specialty', y='cost_per_bene', ax=ax, color='#5C9BE0')
ax.set_title('Top 10 Specialties by Drug Cost per Beneficiary (2023)')
ax.set_xlabel('Specialty')
ax.set_ylabel('Avg Drug Cost per Beneficiary ($)')
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x:,.0f}'))
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

top10_str = df_cpb_top10[['specialty', 'cost_per_bene', 'total_benes']].to_string(index=False)
national_avg = df_cpb['cost_per_bene'].mean()

summary_6 = f"""
National average drug cost per beneficiary across specialties: ${national_avg:,.2f}

Top 10 specialties by cost per beneficiary (min 1,000 beneficiaries):
{top10_str}

Focus on specialties where cost per beneficiary significantly exceeds the national 
average and where brand drugs are the primary driver.
"""

insight_box("Cost per Beneficiary by Specialty", summary_6)
st.divider()

# ── Footer ────────────────────────────────────────────────────────────────────

st.markdown(
    "*Data source: CMS Medicare Part D Prescribers by Provider and Drug, 2023. "
    "AI insights generated by Claude (Anthropic).*"
)