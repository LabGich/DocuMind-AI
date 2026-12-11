from documind_ai.ai.llm_service import generate_response


def main() -> None:
    prompt = (
        "Explain what embedding is in AI engineering?"
        "Keep the explanation suitable for a beginner."
    )

    print("Sending request to Gemini...\n")

    answer = generate_response(prompt)

    print("DocuMind AI response:")
    print("---------------------")
    print(answer)


if __name__ == "__main__":
    main()
