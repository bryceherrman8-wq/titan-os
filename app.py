import os

import openai
import pandas as pd
import requests
import streamlit as st
import yfinance as yf


st.set_page_config(page_title="Master AI Dashboard", layout="wide")


with st.sidebar:
    st.header("API Credentials")
    openai_key = st.text_input(
        "OpenAI API Key",
        value=os.getenv("OPENAI_API_KEY", ""),
        type="password",
    )
    tg_token = st.text_input("Telegram Bot Token", type="password")
    tg_chat_id = st.text_input("Telegram Chat ID")
    st.info("Get your Chat ID from @userinfobot on Telegram.")


def send_telegram_msg(message: str) -> tuple[bool, str]:
    if not tg_token or not tg_chat_id:
        return False, "Telegram credentials were not provided."

    url = f"https://api.telegram.org/bot{tg_token}/sendMessage"
    data = {"chat_id": tg_chat_id, "text": message, "parse_mode": "Markdown"}

    try:
        response = requests.post(url, data=data, timeout=15)
        response.raise_for_status()
    except requests.RequestException as exc:
        return False, f"Telegram alert failed: {exc}"

    return True, "Alert sent to Telegram."


def get_close_series(ticker: str) -> pd.Series:
    data = yf.download(
        ticker,
        period="1mo",
        interval="1d",
        progress=False,
        auto_adjust=True,
    )

    if data.empty or "Close" not in data:
        return pd.Series(dtype="float64")

    close = data["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]

    return close.dropna()


tab1, tab2 = st.tabs(["Stock Monitor", "General Assistant"])


with tab1:
    st.header("Stock Market Monitor & Alerts")
    ticker = st.text_input("Enter Ticker (e.g., NVDA, BTC-USD)", "NVDA").strip().upper()

    if st.button("Check Stock & Send Alert"):
        if not ticker:
            st.error("Please enter a ticker.")
            st.stop()

        with st.spinner(f"Checking {ticker}..."):
            close = get_close_series(ticker)

        if close.empty:
            st.error("Ticker not found or no recent price data was returned.")
            st.stop()

        current_price = float(close.iloc[-1])
        ma_20 = close.rolling(20).mean().iloc[-1]

        st.metric(label=f"{ticker} Price", value=f"${current_price:,.2f}")

        if pd.notna(ma_20) and current_price > float(ma_20):
            advice = (
                f"{ticker} is BULLISH. Price (${current_price:,.2f}) is above "
                f"the 20-day average (${float(ma_20):,.2f})."
            )
            st.success(advice)
        elif pd.notna(ma_20):
            advice = (
                f"{ticker} is BEARISH. Price (${current_price:,.2f}) is below "
                f"the 20-day average (${float(ma_20):,.2f})."
            )
            st.error(advice)
        else:
            advice = (
                f"{ticker} price is ${current_price:,.2f}. Not enough recent data "
                "to calculate the 20-day average."
            )
            st.warning(advice)

        sent, message = send_telegram_msg(f"Stock Update for {ticker}:\n{advice}")
        if sent:
            st.toast(message)
        else:
            st.info(message)

        st.line_chart(close.rename("Close"))


with tab2:
    st.header("Ask the AI Anything")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("How can I help you?"):
        if not openai_key:
            st.warning("Please enter your OpenAI key in the sidebar.")
            st.stop()

        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        try:
            client = openai.OpenAI(api_key=openai_key)
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": "You are a master assistant."},
                    *st.session_state.messages,
                ],
            )
            ans = response.choices[0].message.content or ""
        except openai.OpenAIError as exc:
            ans = f"OpenAI request failed: {exc}"

        with st.chat_message("assistant"):
            st.markdown(ans)

        st.session_state.messages.append({"role": "assistant", "content": ans})
