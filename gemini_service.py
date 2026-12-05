import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
#import streamlit as st

load_dotenv()

# Get API Key
api_key = os.getenv("GOOGLE_API_KEY")



# Initialize Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=api_key,
    temperature=0.3
)


def rewrite_followup_question(question, chat_history=None):

    if not chat_history:
        return question

    history = ""

    for message in chat_history[-6:]:
        role = "User" if message["role"] == "user" else "Assistant"
        history += f"{role}: {message['content']}\n"

    prompt = f"""
You are a query rewriting assistant.

Your task is to convert the current question into a standalone
question using the conversation history.

Rules:
1. Preserve the original meaning.
2. Resolve references such as "it", "they", "them", and "those".
3. Do not answer the question.
4. If the question is already standalone, return it unchanged.
5. Return only the rewritten question.

CONVERSATION HISTORY:
{history}

CURRENT QUESTION:
{question}

STANDALONE QUESTION:
"""

    try:
        response = llm.invoke(prompt)
        content = response.content

        if isinstance(content, list):
            content = "\n".join(
                item if isinstance(item, str)
                else item.get("text", "")
                for item in content
                if isinstance(item, (str, dict))
            )

        rewritten_question = str(content).strip()

        return rewritten_question or question

    except Exception:
        return question


def generate_answer(question, chunks, chat_history=None, graph_context=None):
    graph_information = "\n".join(graph_context or [])
    context = "\n\n".join(
    [
        f"Source: {chunk['filename']} | Page: {chunk['page']}\n{chunk['text']}"
        for chunk in chunks
    ]
)

    history = ""

    if chat_history:
        for message in chat_history[-6:]:
            role = "User" if message["role"] == "user" else "Assistant"
            history += f"{role}: {message['content']}\n"

    prompt = f"""

You are an AI Document Q&A Assistant with graph-enhanced reasoning.

INSTRUCTIONS:

1. Answer using the retrieved document chunks as your primary evidence.
2. Use knowledge graph relationships to identify relevant connections.
3. Combine document evidence and graph information when useful.
4. Treat graph relationships as supporting context, not independent proof.
5. Do not introduce facts that are not supported by the document.
6. Cite the original filename and page number for factual claims.
7. Include only sources that directly support your answer.
8. Avoid repeating the same information.
9. Keep answers concise, clear, and relevant.
10. If information is missing, clearly state that it could not be found.

For follow-up questions, use conversation history to understand
the context. Do not assume a new question is a follow-up unless
the conversation makes that clear.

If the document contains relevant information, answer using it.
If it contains no relevant information, reply:
"I couldn't find this information in the uploaded document."

CONVERSATION HISTORY:
{history}

DOCUMENT CONTEXT:
{context}

KNOWLEDGE GRAPH:
{graph_information}

CURRENT QUESTION:
{question}

ANSWER:
"""

    try:
        response = llm.invoke(prompt)
        content = response.content

        if isinstance(content, list):
            text_parts = []

            for item in content:
                if isinstance(item, str):
                    text_parts.append(item)
                elif isinstance(item, dict):
                    text_parts.append(item.get("text", ""))

            content = "\n".join(text_parts)

        return str(content)

    except Exception as e:
        return f"⚠️ Gemini API Error:\n\n{str(e)}"



def verify_answer_grounding(question, answer, chunks, graph_context=None):
    context = "\n\n".join(
        [
            f"Source: {chunk['filename']} | Page: {chunk['page']}\n{chunk['text']}"
            for chunk in chunks
        ]
    )

    graph_information = "\n".join(graph_context or [])

    verification_prompt = f"""
You are a strict RAG answer-grounding evaluator.

Evaluate the generated answer using the retrieved document context.

Choose exactly ONE status:

SUPPORTED:
All important factual claims in the answer are supported
by the retrieved document context.

UNSUPPORTED:
The answer contains factual claims that contradict the
retrieved document context or introduce unsupported facts.

NOT_FOUND_IN_CONTEXT:
The answer explicitly states that the requested information
could not be found in the retrieved context, without inventing
an answer.

UNCERTAIN:
There is insufficient evidence to determine whether the
answer is supported.

Rules:
1. Evaluate factual claims, not just citation presence.
2. Document context is the primary evidence.
3. Knowledge graph information is supporting context only.
4. Do not treat a correct abstention as an unsupported answer.
5. Do not assume information is absent from the entire PDF
   merely because it is absent from the retrieved chunks.
6. Do not mark an answer SUPPORTED merely because it contains
   a citation.
7. If the answer mixes supported and unsupported factual claims,
   choose UNSUPPORTED.
8. If the answer states that the information requested
   in the current question is not mentioned in the documents,
   return NOT_FOUND_IN_CONTEXT, even if it includes other
   supported background information.

CURRENT QUESTION:
{question}

DOCUMENT CONTEXT:
{context}

KNOWLEDGE GRAPH:
{graph_information}

GENERATED ANSWER:
{answer}

Return exactly:
STATUS: one of SUPPORTED, UNSUPPORTED,
NOT_FOUND_IN_CONTEXT, UNCERTAIN

REASON: Brief explanation.
"""

    try:
        response = llm.invoke(verification_prompt)
        result = response.content

        if isinstance(result, list):
            result = "\n".join(
                item if isinstance(item, str)
                else item.get("text", "")
                for item in result
                if isinstance(item, (str, dict))
            )

        result = str(result).strip()

        import re

        match = re.search(
            r"STATUS:\s*(SUPPORTED|UNSUPPORTED|NOT_FOUND_IN_CONTEXT|UNCERTAIN)\b",
            result,
            re.IGNORECASE
        )

        status = match.group(1).upper() if match else "UNCERTAIN"

        return status, result

    except Exception as e:
        return "CHECK_FAILED", str(e)
