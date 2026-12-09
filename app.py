"""Streamlit UI for the offline science reasoning verifier."""

from __future__ import annotations

import streamlit as st

from orchestrator import VerificationPipeline


st.set_page_config(page_title="Physics Reasoning Verifier", page_icon="P", layout="wide")

st.title("Physics Reasoning Verifier")
st.caption("Offline Generator → symbolic Critic → feedback → verified distillation")

EXAMPLES = {
    "Two-level Hamiltonian": "Verify that a two-level Hamiltonian is Hermitian and find its eigenvalues.",
    "Kinetic-energy dimensions": "Check the dimensions of the classical kinetic-energy formula.",
    "Trigonometric identity": "Verify the double-angle identity for sine.",
}

selected = st.selectbox("Example", list(EXAMPLES))
question = st.text_area("Physics question", value=EXAMPLES[selected], height=100)

if st.button("Generate and verify", type="primary", use_container_width=True):
    try:
        result = VerificationPipeline().run(question)
    except ValueError as exc:
        st.error(str(exc))
    else:
        if result["verified"]:
            st.success(f"Verified after {len(result['attempts'])} attempt(s). Saved to dataset.")
        else:
            st.error("Verification failed after the maximum number of attempts.")

        for attempt in result["attempts"]:
            status = "passed" if attempt["review"]["passed"] else "failed"
            with st.expander(f"Attempt {attempt['number']} · {status}", expanded=True):
                left, right = st.columns(2)
                with left:
                    st.subheader("Generator")
                    st.write(attempt["draft"]["reasoning"])
                    st.code(attempt["draft"]["answer"], language="text")
                with right:
                    st.subheader("Critic")
                    for check in attempt["review"]["checks"]:
                        icon = "PASS" if check["passed"] else "FAIL"
                        st.markdown(f"**{icon} · {check['check']}**")
                        st.write(check["message"])
                        if check["details"]:
                            st.json(check["details"])

        st.subheader("Verified result")
        st.write(result["reasoning"])
        st.code(result["answer"], language="text")
