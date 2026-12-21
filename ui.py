import requests
import streamlit as st

st.set_page_config(page_title="SpamShield", page_icon="🛡️")
st.caption("SPAMSHIELD   /   LOCAL SMS CLASSIFIER")
st.title("Check a text message")
st.write("Paste an English SMS. The model can flag spam, suggest review or predict ham (legitimate).")
with st.form("sms"):
    text = st.text_area("Message", height=155, max_chars=2000,
                        placeholder="Enter a message without personal details")
    submit = st.form_submit_button("Check message", type="primary")
if submit:
    if not text.strip():
        st.warning("Enter a message first.")
    else:
        try:
            r = requests.post("http://127.0.0.1:8123/predict", json={"text": text}, timeout=5)
            r.raise_for_status()
            result = r.json()
            left, right = st.columns(2)
            left.metric("Decision", result["decision"].title())
            right.metric("Spam score", f"{result['score']:.5f}")
            st.progress(result["score"])
            if result["truncated"]:
                st.warning("Only the first 120 tokens were analyzed.")
            if result["decision"] == "review":
                st.info("The model abstained. Check the sender independently.")
        except requests.RequestException:
            st.error("Prediction failed. Check that the local API is running on port 8123.")
st.divider()
st.caption("Research prototype • Scores are uncalibrated. No prediction verifies a link or sender. The app does not save submitted messages.")
