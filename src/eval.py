import logging
from src.generate import generate_answer

# Configure logging (reuse same style)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)

# Evaluation questions
QUESTIONS = [
    "How many sick leaves do employees get?",
    "What are the working hours?",
    "Who approves leave requests?",
    "What is the company's maternity leave for contractors in Europe?"
]

def run_evaluation():
    print("\n🧪 Running RAG Evaluation\n" + "=" * 40)

    for i, question in enumerate(QUESTIONS, start=1):
        print(f"\n🔹 Question {i}:")
        print(question)

        answer = generate_answer(question)

        print("\n🟢 Answer:")
        print(answer)
        print("-" * 40)

if __name__ == "__main__":
    run_evaluation()
