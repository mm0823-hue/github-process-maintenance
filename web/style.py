"""Small, dependency-free visual layer for Streamlit."""

from __future__ import annotations

import streamlit as st


APP_CSS = """
<style>
:root {
  --sm-ink: #162033;
  --sm-muted: #5f6b7c;
  --sm-blue: #2457d6;
  --sm-cyan: #0f8b8d;
  --sm-paper: #f7f9fd;
  --sm-line: rgba(36, 87, 214, 0.14);
}
.stApp {
  background:
    radial-gradient(circle at 88% 2%, rgba(15, 139, 141, 0.11), transparent 30rem),
    linear-gradient(180deg, #fbfcff 0%, #f4f7fc 100%);
  color: var(--sm-ink);
}
.block-container {
  max-width: 1220px;
  padding-top: 1.6rem;
  padding-bottom: 4rem;
}
.sm-hero {
  position: relative;
  overflow: hidden;
  padding: 2.2rem 2.4rem;
  border: 1px solid rgba(255,255,255,.7);
  border-radius: 28px;
  color: white;
  background:
    radial-gradient(circle at 84% 30%, rgba(112, 218, 205, .35), transparent 20rem),
    linear-gradient(126deg, #172a53 0%, #21499c 54%, #0f7e86 100%);
  box-shadow: 0 22px 60px rgba(29, 63, 120, .18);
}
.sm-hero::after {
  content: "";
  position: absolute;
  right: -42px;
  bottom: -96px;
  width: 280px;
  height: 280px;
  border: 38px solid rgba(255,255,255,.08);
  border-radius: 50%;
}
.sm-kicker {
  font-size: .78rem;
  letter-spacing: .16em;
  text-transform: uppercase;
  opacity: .8;
  margin-bottom: .55rem;
}
.sm-hero h1 {
  margin: 0;
  font-size: clamp(2.1rem, 4vw, 3.4rem);
  line-height: 1.08;
  letter-spacing: -.04em;
}
.sm-hero p {
  max-width: 760px;
  margin: .9rem 0 0;
  color: rgba(255,255,255,.82);
  font-size: 1rem;
  line-height: 1.75;
}
.sm-badge-row {
  display: flex;
  flex-wrap: wrap;
  gap: .55rem;
  margin-top: 1.25rem;
}
.sm-badge {
  display: inline-flex;
  align-items: center;
  gap: .42rem;
  padding: .42rem .72rem;
  border-radius: 999px;
  background: rgba(255,255,255,.12);
  border: 1px solid rgba(255,255,255,.16);
  font-size: .78rem;
}
.sm-dot {
  width: .48rem;
  height: .48rem;
  border-radius: 50%;
  background: #71ead7;
  box-shadow: 0 0 0 4px rgba(113,234,215,.14);
}
.sm-section {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 1rem;
  margin: 1.35rem 0 .72rem;
}
.sm-section h3 {
  margin: 0;
  font-size: 1.13rem;
  letter-spacing: -.01em;
}
.sm-section span {
  color: var(--sm-muted);
  font-size: .82rem;
}
.sm-card {
  height: 100%;
  padding: 1rem 1.05rem;
  border: 1px solid var(--sm-line);
  border-radius: 18px;
  background: rgba(255,255,255,.8);
  box-shadow: 0 8px 30px rgba(34, 60, 110, .055);
}
.sm-card-label {
  color: var(--sm-muted);
  font-size: .74rem;
  letter-spacing: .08em;
  text-transform: uppercase;
  margin-bottom: .38rem;
}
.sm-card-value {
  color: var(--sm-ink);
  font-size: 1.35rem;
  font-weight: 700;
  word-break: break-word;
}
.sm-card-note {
  color: var(--sm-muted);
  font-size: .78rem;
  margin-top: .35rem;
  line-height: 1.55;
}
.sm-pill {
  display: inline-flex;
  padding: .34rem .65rem;
  border-radius: 999px;
  font-size: .78rem;
  font-weight: 650;
}
.sm-pill.good { color: #057a4b; background: #e8f7ef; }
.sm-pill.warn { color: #9a5a00; background: #fff4dc; }
.sm-pill.bad { color: #a12c36; background: #fdebed; }
.sm-pill.neutral { color: #40506a; background: #edf1f8; }
.sm-data-note {
  padding: .76rem .9rem;
  border-left: 3px solid #7b93c6;
  border-radius: 0 10px 10px 0;
  color: #4c5a72;
  background: rgba(238, 243, 252, .92);
  font-size: .84rem;
  line-height: 1.65;
}
.sm-missing {
  padding: .9rem;
  border: 1px dashed #b8c2d3;
  border-radius: 12px;
  color: #667184;
  background: rgba(255,255,255,.55);
  font-size: .85rem;
}
[data-testid="stSidebar"] {
  background: rgba(247, 249, 253, .96);
  border-right: 1px solid rgba(46, 76, 135, .08);
}
[data-testid="stSidebar"] .block-container {
  padding-top: 1.2rem;
}
[data-testid="stTabs"] [data-baseweb="tab-list"] {
  gap: .35rem;
  padding: .35rem;
  border-radius: 14px;
  background: rgba(232, 237, 247, .8);
}
[data-testid="stTabs"] [data-baseweb="tab"] {
  height: 2.75rem;
  padding: 0 1.1rem;
  border-radius: 11px;
}
[data-testid="stTabs"] [aria-selected="true"] {
  background: white;
  box-shadow: 0 4px 14px rgba(40, 65, 112, .08);
}
[data-testid="stMetric"] {
  padding: .8rem .9rem;
  border: 1px solid var(--sm-line);
  border-radius: 15px;
  background: rgba(255,255,255,.82);
}
div[data-testid="stFileUploader"] {
  padding: .3rem;
  border-radius: 16px;
}
.stButton > button, .stDownloadButton > button {
  border-radius: 11px;
  font-weight: 650;
}
.stButton > button[kind="primary"] {
  border: 0;
  background: linear-gradient(120deg, #2457d6 0%, #0f8b8d 100%);
  box-shadow: 0 8px 22px rgba(31, 88, 157, .18);
}
.stButton > button[kind="primary"]:hover {
  border: 0;
  background: linear-gradient(120deg, #1e4bbd 0%, #0b7779 100%);
}
[data-testid="stFileUploaderDropzone"] button {
  border-color: rgba(36, 87, 214, .25);
  color: #2457d6;
}
[data-testid="stSidebar"] code {
  font-size: .68rem;
  white-space: normal;
  word-break: break-word;
}
@media (max-width: 700px) {
  .sm-hero { padding: 1.55rem 1.25rem; border-radius: 20px; }
  .block-container { padding-left: 1rem; padding-right: 1rem; }
}
</style>
"""


def inject_css() -> None:
    st.markdown(APP_CSS, unsafe_allow_html=True)
