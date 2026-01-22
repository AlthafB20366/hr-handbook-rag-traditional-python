import os
import logging
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

from src.query import retrieve
from src.config import TOP_K, MODEL_NAME, TEMPERATURE, DOCUMENT_NAME


logger = logging.getLogger(__name__)

# Load environment variables
env_path = Path(__file__).parent.parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

# Initialize Groq client
client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def build_context(retrieved_chunks):
    """
    Combine retrieved chunks into a single context string
    """
    context_blocks = []

    for chunk in retrieved_chunks:
        block = f"""
Section: {chunk['section']}
Content: {chunk['content']}
"""
        context_blocks.append(block.strip())

    return "\n\n".join(context_blocks)


def generate_answer(question: str):
    logger.info("Generating answer for question: %s", question)

    retrieved_chunks = retrieve(question, top_k=TOP_K)

    if not retrieved_chunks:
        logger.warning(
            "No relevant chunks found for question: %s",
            question
        )
        return "I don't have enough information to answer that."

    context = build_context(retrieved_chunks)

    sources = sorted(
        set(chunk["section"] for chunk in retrieved_chunks)
    )

    citation_text = "\n".join(
        f"• {source} – {DOCUMENT_NAME}" for source in sources
    )

    system_prompt = (
        "You are an HR policy assistant. "
        "You must answer strictly using the provided context. "
        "Do not use external knowledge. "
        "If the answer is not present in the context, say: "
        "'I don't have enough information to answer that.'"
    )

    user_prompt = f"""
Context:
{context}

Question:
{question}
""".strip()

    logger.info("Calling Groq LLM with %d context chunks", len(retrieved_chunks))

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=TEMPERATURE
    )

    answer_text = response.choices[0].message.content.strip()

    final_response = f"""
Answer:
{answer_text}

Source:
{citation_text}
""".strip()

    return final_response




if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

    question = "What is the company's maternity leave for contractors in Europe?"
    answer = generate_answer(question)

    print("\n🧠 Question:")
    print(question)

    print("\n✅ Answer:")
    print(answer)
