import os
import streamlit as st
from dotenv import load_dotenv
from google import genai

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

st.set_page_config(
    page_title="AI Code Explainer",
    page_icon="💻",
    layout="wide"
)

st.title("💻 AI Code Explainer")

st.write(
    "Paste your code and get explanation, complexity analysis, bugs, "
    "optimization suggestions, and interview-style explanation."
)

if not GEMINI_API_KEY:
    st.error("GEMINI_API_KEY is missing. Please add it to your .env file.")
    st.stop()

client = genai.Client(api_key=GEMINI_API_KEY)

language = st.selectbox(
    "Select Programming Language",
    ["Java", "Python", "C++", "JavaScript", "C", "SQL", "Other"]
)

analysis_type = st.selectbox(
    "What do you want to analyze?",
    [
        "Full Code Review",
        "Explain Code",
        "Find Bugs",
        "Time and Space Complexity",
        "Optimize Code",
        "Interview Explanation"
    ]
)

code = st.text_area(
    "Paste your code here",
    height=300,
    placeholder="Paste your code here..."
)


def build_prompt(language, analysis_type, code):
    prompt = (
        f"You are an expert software engineer and coding interview mentor.\n\n"
        f"Analyze the following {language} code.\n\n"
        f"Analysis Type: {analysis_type}\n\n"
        f"Code:\n"
        f"{code}\n\n"
        f"Please provide the response in this format:\n\n"
        f"1. Overview\n"
        f"Explain what the code does in simple words.\n\n"
        f"2. Step-by-step Explanation\n"
        f"Explain the code line by line or block by block.\n\n"
        f"3. Important Concepts Used\n"
        f"Mention important programming concepts used in the code.\n\n"
        f"4. Bugs or Issues\n"
        f"Point out bugs, edge cases, or bad practices if any.\n\n"
        f"5. Time Complexity\n"
        f"Explain the time complexity clearly.\n\n"
        f"6. Space Complexity\n"
        f"Explain the space complexity clearly.\n\n"
        f"7. Optimization Suggestions\n"
        f"Suggest improvements if possible.\n\n"
        f"8. Interview Explanation\n"
        f"Explain how I can describe this code in an interview.\n"
    )

    return prompt


if st.button("Analyze Code"):
    if not code.strip():
        st.warning("Please paste some code first.")
    else:
        with st.spinner("Analyzing your code..."):
            try:
                prompt = build_prompt(language, analysis_type, code)

                response = client.models.generate_content(
                    model="gemini-3.5-flash",
                    contents=prompt
                )

                result = response.text

                st.subheader("AI Explanation")
                st.markdown(result)

            except Exception as e:
                error_message = str(e)

                if "API_KEY_INVALID" in error_message or "invalid" in error_message.lower():
                    st.error("Invalid Gemini API key. Please check your GEMINI_API_KEY in the .env file.")
                elif "quota" in error_message.lower():
                    st.error("Gemini API quota exceeded. Please wait or check your Google AI Studio limits.")
                else:
                    st.error(f"Something went wrong: {e}")