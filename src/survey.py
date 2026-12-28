import streamlit as st
from rag_llm import ask

st.title("📊 Financial Report Assistant")

st.write("Ask a question about the financial reports.")

question = st.text_input(
    "Your question:",
    placeholder="e.g. What was Visa's profit in 2025?"
)

if st.button("Ask"):

    if question:
        with st.spinner("Searching the financial reports..."):

            answer, sources = ask(question)

        st.subheader("🤖 Answer")
        st.write(answer)

        st.subheader("📄 Sources")

        for source in sources:
            st.write("•", source)

    else:
        st.warning("Please enter a question.")