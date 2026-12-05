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