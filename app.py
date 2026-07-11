"""
===========================================================
VidyaBot - AI Learning Companion

Main Entry Point of the Application

Flow:
1. Create Vector Database (Only First Time)
2. Load Retriever
3. Load Gemini LLM
4. Take User Question
5. Query Guardrail
6. Retrieve Relevant Context
7. Generate Answer
8. Response Guardrail
9. Save Evaluation Metrics
10. Display Final Response
===========================================================
"""

import os
import csv
import time

from config import DATA_PATH, VECTOR_DB_PATH

from utils.loader import load_documents
from utils.splitter import split_documents
from utils.vectorstore import create_vector_store
from utils.retriever import get_retriever
from utils.llm import load_llm

from prompts.prompt import PROMPT

from guardrails.query_guardrail import is_query_allowed
from guardrails.response_guardrail import is_response_safe

from utils.logging_config import logger


def main():

    logger.info("VidyaBot Started")

    # ============================================
    # Create Vector Database
    # ============================================

    if not os.path.exists(VECTOR_DB_PATH):

        logger.info("Creating Vector Database...")

        documents = load_documents(DATA_PATH)

        chunks = split_documents(documents)

        create_vector_store(chunks)

        logger.info("Vector Database Created Successfully.")

    else:

        logger.info("Existing Vector Database Found.")

    # ============================================
    # Load Retriever
    # ============================================

    retriever = get_retriever()

    logger.info("Retriever Loaded Successfully.")

    # ============================================
    # Load LLM
    # ============================================

    llm = load_llm()

    logger.info("Gemini Model Loaded Successfully.")

    # ============================================
    # Evaluation CSV
    # ============================================

    os.makedirs("metrics", exist_ok=True)

    csv_file = "metrics/evaluation.csv"

    if not os.path.exists(csv_file):

        with open(csv_file, "w", newline="", encoding="utf-8") as file:

            writer = csv.writer(file)

            writer.writerow([
                "Question",
                "Similarity Score",
                "Retrieved Chunks",
                "Retrieval Time (sec)",
                "Response Time (sec)",
                "Status"
            ])

    # ============================================
    # Welcome
    # ============================================

    print("=" * 60)
    print("🤖 Welcome to VidyaBot")
    print("Type 'exit' anytime to quit.")
    print("=" * 60)

    while True:

        question = input("\nYou : ").strip()

        if not question:

            print("Please enter a question.")
            continue

        if question.lower() == "exit":

            logger.info("User Exited Application.")

            print("\nThank you for using VidyaBot!")

            break

        logger.info(f"User Question : {question}")

        # ============================================
        # Query Guardrail
        # ============================================

        allowed, score = is_query_allowed(question)

        if not allowed:

            logger.warning("Query rejected by Query Guardrail.")

            print("\nVidyaBot :")
            print("Sorry! This question is outside the uploaded study material.")

            with open(csv_file, "a", newline="", encoding="utf-8") as file:

                writer = csv.writer(file)

                writer.writerow([
                    question,
                    round(score, 3),
                    0,
                    0,
                    0,
                    "Rejected by Query Guardrail"
                ])

            continue

        try:

            # ============================================
            # Retrieval
            # ============================================

            retrieval_start = time.time()

            docs = retriever.invoke(question)

            # print(f"\nRetrieved {len(docs)} chunks")

            logger.info(f"{len(docs)} Chunks Retrieved")

            retrieval_time = round(
                time.time() - retrieval_start,
                3
            )

            if not docs:

                print("\nVidyaBot :")
                print("No relevant information found in the uploaded documents.")

                with open(csv_file, "a", newline="", encoding="utf-8") as file:

                    writer = csv.writer(file)

                    writer.writerow([
                        question,
                        round(score, 3),
                        0,
                        retrieval_time,
                        0,
                        "No Retrieval"
                    ])

                continue

            logger.info(f"{len(docs)} Chunks Retrieved")

            # ============================================
            # Context
            # ============================================

            context = "\n\n".join(
                doc.page_content
                for doc in docs
            )

            # print("\nRetrieved Context:\n")
            # print(context[:500])

            prompt = PROMPT.format(
                context=context,
                question=question
            )

            # ============================================
            # LLM Response
            # ============================================

            response_start = time.time()

            response = llm.invoke(prompt)

            response_time = round(
                time.time() - response_start,
                3
            )

            answer = response.content

            # ============================================
            # Response Guardrail
            # ============================================

            if not is_response_safe(
                question,
                context,
                answer
            ):

                print("\nVidyaBot :")
                print("⚠️ I couldn't generate a reliable answer from the uploaded documents.")

                with open(csv_file, "a", newline="", encoding="utf-8") as file:

                    writer = csv.writer(file)

                    writer.writerow([
                        question,
                        round(score, 3),
                        len(docs),
                        retrieval_time,
                        response_time,
                        "Blocked"
                    ])

                continue

            # ============================================
            # Save Evaluation Metrics
            # ============================================

            with open(csv_file, "a", newline="", encoding="utf-8") as file:

                writer = csv.writer(file)

                writer.writerow([
                    question,
                    round(score, 3),
                    len(docs),
                    retrieval_time,
                    response_time,
                    "Success"
                ])

            # ============================================
            # Final Answer
            # ============================================

            print("\nVidyaBot :\n")

            print(answer)

        except Exception as e:

            logger.exception("Application Error")

            with open(csv_file, "a", newline="", encoding="utf-8") as file:

                writer = csv.writer(file)

                writer.writerow([
                    question,
                    round(score, 3),
                    0,
                    0,
                    0,
                    "Failed"
                ])

            print("\n================ ERROR ================")
            print(e)
            print("=======================================")


if __name__ == "__main__":
    main()