"""ReviewPulse Streamlit app.  Run: streamlit run app.py"""

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from reviewpulse import analytics as A
from reviewpulse.agent import ReviewAgent, release_brief
from reviewpulse.ingest import fetch_reviews
from reviewpulse.llm import ChatClient, LLMError
from reviewpulse.store import ReviewStore
from reviewpulse.tools import ReviewContext

# App Store ids (the number after "id" in an apps.apple.com URL).
PRESET_APPS = {
    "Apple Music": "1108187390",
    "Apple TV": "1174078549",
    "Apple Podcasts": "525463029",
    "Apple Books": "364709193",
    "Apple Store": "375380948",
}
DEMO_PATH = Path(__file__).parent / "data" / "sample_reviews.json"

st.set_page_config(page_title="ReviewPulse", page_icon="📈", layout="wide")


@st.cache_resource
def get_store():
    return ReviewStore(os.getenv("REVIEWPULSE_DB", "reviewpulse.db"))


@st.cache_data(ttl=3600, show_spinner="Fetching reviews from the App Store…")
def load_live(app_id: str, country: str, pages: int) -> pd.DataFrame:
    store = get_store()
    store.upsert(fetch_reviews(app_id, country=country, pages=pages))
    return store.load(app_id, country)


@st.cache_data
def load_demo() -> pd.DataFrame:
    return pd.DataFrame(json.loads(DEMO_PATH.read_text())["reviews"])


@st.cache_resource(show_spinner="Analyzing reviews…")
def build_context(cache_key: str, _df: pd.DataFrame, app_name: str) -> ReviewContext:
    # Leading underscore: Streamlit does not hash _df; cache_key identifies the data.
    return ReviewContext.build(_df, app_name=app_name)


def get_client():
    key = st.session_state.get("api_key") or os.getenv("GROQ_API_KEY")
    try:
        key = key or st.secrets.get("GROQ_API_KEY")
    except Exception:
        pass
    if not key:
        return None
    try:
        return ChatClient(api_key=key)
    except LLMError:
        return None


# ------------------------------------------------------------------ sidebar -- #
with st.sidebar:
    st.title("📈 ReviewPulse")
    st.caption("App Store review intelligence agent")
    source = st.radio("Data", ["Live App Store", "Demo data (synthetic)"])
    if source == "Live App Store":
        choice = st.selectbox("App", [*PRESET_APPS, "Other (enter App ID)"])
        app_id = (st.text_input("App Store ID", placeholder="e.g. 1108187390")
                  if choice.startswith("Other") else PRESET_APPS[choice])
        app_name = choice if not choice.startswith("Other") else f"App {app_id}"
        country = st.text_input("Country code", "us", max_chars=2).lower()
        pages = st.slider("Pages (50 reviews each)", 1, 10, 10)
    st.divider()
    st.text_input("Groq API key (optional)", type="password", key="api_key",
                  help="Enables the chat agent. Without it you still get the automatic brief.")

if source == "Live App Store":
    if not app_id:
        st.info("Enter an App Store ID to begin.")
        st.stop()
    try:
        df = load_live(app_id, country, pages)
    except Exception as exc:
        st.error(f"Could not fetch reviews: {exc}")
        st.stop()
else:
    df = load_demo()
    app_name = "Demo Music (synthetic data)"
    st.warning("Demo mode: these reviews are synthetic, with a planted bad release in v9.3.")

if df.empty:
    st.warning("No reviews found for this app and country.")
    st.stop()

ctx = build_context(f"{app_name}|{len(df)}|{df['review_id'].iloc[-1]}", df, app_name)
summary = A.version_summary(ctx.df)
regressions = A.detect_regressions(ctx.df)

# ------------------------------------------------------------------- header -- #
st.header(app_name)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Reviews", f"{len(ctx.df):,}")
c2.metric("Avg rating", f"{ctx.df['rating'].mean():.2f}★")
c3.metric("Versions", len(summary))
c4.metric("Regressions flagged", len(regressions))

tab_health, tab_issues, tab_ask, tab_brief = st.tabs(
    ["Release health", "Top issues", "Ask ReviewPulse", "Brief"])

with tab_health:
    for r in regressions:
        st.error(f"**v{r['version']}** rating fell {r['previous_avg_rating']} → "
                 f"{r['avg_rating']} ({r['change']:+}) vs v{r['previous_version']}  ·  "
                 f"95% CI {r['ci_95']}  ·  n={r['n']}")
    if not regressions:
        st.success("No significant rating regressions between releases.")
    chart = summary.set_index("version")
    left, right = st.columns(2)
    left.subheader("Average rating by version")
    left.line_chart(chart["avg_rating"])
    right.subheader("% negative (1-2★) by version")
    right.bar_chart(chart["pct_negative"])
    st.dataframe(summary, width="stretch", hide_index=True)
    st.caption("Versions with very few reviews are noisy; regressions need ≥15 reviews "
               "per release and a bootstrap CI below zero.")

with tab_issues:
    if not ctx.topics:
        st.info("Not enough negative reviews to learn complaint themes.")
    else:
        st.subheader("Complaint themes (TF-IDF + NMF on 1-2★ reviews)")
        st.dataframe(pd.DataFrame(ctx.topics)[["label", "n_reviews", "share_of_reviews",
                                               "avg_rating", "top_terms"]],
                     width="stretch", hide_index=True)
        share = A.topic_share_by_version(ctx.df, ctx.assigned)
        share.columns = [next(t["label"] for t in ctx.topics if t["topic_id"] == c)
                         for c in share.columns]
        st.subheader("% of each version's reviews in each theme")
        st.dataframe(share, width="stretch")
        version = st.selectbox("Explain a release", ctx.versions[::-1])
        st.json(A.release_diff(ctx.df, ctx.topics, ctx.assigned, version))

with tab_ask:
    client = get_client()
    if client is None:
        st.info("Add a Groq API key in the sidebar to chat with the agent. "
                "Free keys: console.groq.com")
    st.caption("Try: *Why did the latest release do worse?* · *What are people saying "
               "about offline downloads?* · *Which version had the most crash complaints?*")
    st.session_state.setdefault("chat", [])
    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
    if q := st.chat_input("Ask about these reviews", disabled=client is None):
        st.session_state.chat.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                history = st.session_state.chat[:-1][-6:]
                res = ReviewAgent(ctx, client=client).run(q, history=history)
            st.markdown(res.answer)
            if res.unverified_ids:
                st.warning(f"Removed {len(res.unverified_ids)} citation(s) no tool returned.")
            with st.expander(f"Agent trace ({len(res.trace)} tool calls)"):
                for step in res.trace:
                    st.markdown(f"**{step['tool']}** `{json.dumps(step['args'])}`")
                    st.json(step["result"], expanded=False)
        st.session_state.chat.append({"role": "assistant", "content": res.answer})

with tab_brief:
    st.markdown(release_brief(ctx))
