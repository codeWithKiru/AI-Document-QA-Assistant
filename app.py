import asyncio
import re

try:
    asyncio.get_event_loop()
except RuntimeError:
    asyncio.set_event_loop(asyncio.new_event_loop())

import streamlit as st
import streamlit.components.v1 as components
import time

from io import BytesIO
from datetime import datetime

from reportlab.platypus import SimpleDocTemplate, Paragraph
from reportlab.lib.styles import getSampleStyleSheet

from pdf_reader import extract_text
from text_splitter import split_text
from rag import create_vector_store, retrieve_chunks
from evaluation import evaluate_retrieval
from gemini_service import generate_answer, rewrite_followup_question, verify_answer_grounding
from suggestions import generate_suggested_questions
from insights import generate_document_insights

#import langchain_google_genai
#import google.genai

#st.write("LangChain Google GenAI:", langchain_google_genai.__version__)
#st.write("Google GenAI:", google.genai.__version__)

from knowledge_graph import (
    create_knowledge_graph,
    extract_relationships,
    add_relationship,
    retrieve_graph_context
)

st.set_page_config(
    page_title="AI Document Q&A Assistant",
    page_icon="📄",
    layout="wide"
)

# -------------------------------
# Create PDF Chat Export
# -------------------------------

def create_chat_pdf(messages):

    buffer = BytesIO()

    doc = SimpleDocTemplate(buffer)

    styles = getSampleStyleSheet()

    story = []

    story.append(
        Paragraph(
            "<b>AI Document Q&A Chat History</b>",
            styles["Title"]
        )
    )

    story.append(
        Paragraph(
            f"Generated on: {datetime.now().strftime('%d %B %Y, %I:%M %p')}",
            styles["Normal"]
        )
    )

    story.append(Paragraph("<br/><br/>", styles["Normal"]))

    for msg in messages:

        if msg["role"] == "user":

            story.append(
                Paragraph(
                    f"<b>👤 User:</b> {msg['content']}",
                    styles["BodyText"]
                )
            )

        else:

            story.append(
                Paragraph(
                    f"<b>🤖 Assistant:</b> {msg['content']}",
                    styles["BodyText"]
                )
            )

        story.append(
            Paragraph("<br/>", styles["Normal"])
        )

    doc.build(story)

    buffer.seek(0)

    return buffer


# -------------------------------
# Session State
# -------------------------------

defaults = {
    "messages": [],
    "vector_store": None,
    "uploaded": False,
    "total_documents": 0,
    "total_pages": 0,
    "total_chunks": 0,
    "suggested_questions": [],
    "document_insights": "",
    "chat_title": "New Chat",
    "chat_history": [],
    "uploader_key": 0
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# -------------------------------
# Sidebar
# -------------------------------

with st.sidebar:

    st.title("📄 AI Document Assistant")

    if st.button("➕ New Chat", use_container_width=True):

        if st.session_state.messages:

            st.session_state.chat_history.append(
                {
                    "title": st.session_state.chat_title,
                    "messages": st.session_state.messages.copy()
                }
            )

        # Reset everything related to the current chat
        st.session_state.messages = []
        st.session_state.chat_title = "New Chat"


        st.session_state.uploaded = False
        st.session_state.vector_store = None
        st.session_state.knowledge_graph = None
        st.session_state.total_documents = 0
        st.session_state.total_pages = 0
        st.session_state.total_chunks = 0
        st.session_state.suggested_questions = []
        st.session_state.document_insights = ""
        st.session_state.uploader_key += 1

        st.rerun()

    uploaded_files = st.file_uploader(
        "Upload PDF Documents",
        type=["pdf"],
        accept_multiple_files=True,
        key=f"uploader_{st.session_state.uploader_key}"
    )

    if st.button("📥 Process Documents"):

        if uploaded_files:

            with st.spinner("Reading and processing PDFs..."):

                pages = extract_text(uploaded_files)
                chunks = split_text(pages)
                # Build knowledge graph
                graph = create_knowledge_graph()

                for chunk in chunks:
                    relationships = extract_relationships(
                        chunk["text"],
                        chunk["filename"],
                        chunk["page"]
                    )

                    for item in relationships:
                        add_relationship(
                            graph,
                            item["subject"],
                            item["relation"],
                            item["object"],
                            item["filename"],
                            item["page"]
                        )

                st.session_state.knowledge_graph = graph

                total_relationships = sum(
                    len(data.get("relationships", []))
                    for _, _, data in graph.edges(data=True)
                )

                st.info(
                    f"Knowledge Graph: {graph.number_of_nodes()} entities, "
                    f"{total_relationships} relationships"
                )
                vector_store = create_vector_store(chunks)

                st.session_state.vector_store = vector_store
                st.session_state.uploaded = True
                st.session_state.messages = []

                st.session_state.total_documents = len(uploaded_files)
                st.session_state.total_pages = len(pages)
                st.session_state.total_chunks = len(chunks)


                if len(uploaded_files) == 1:
                    st.session_state.chat_title = uploaded_files[0].name
                else:
                    st.session_state.chat_title = f"{len(uploaded_files)} Documents"

                #st.session_state.suggested_questions = (
                #  generate_suggested_questions(chunks)
                #)

                st.session_state.document_insights = (
                   generate_document_insights(chunks)
                )

                #st.session_state.suggested_questions = []

                #st.session_state.document_insights = ""

            st.success("✅ Documents processed successfully!")
            st.info("💬 Your documents are ready. You can now ask questions below.")

        else:
            st.warning("Please upload at least one PDF.")

    st.divider()

    if st.button("🗑 Clear Chat"):

        if st.session_state.messages:

            st.session_state.chat_history.append(
                {
                    "title": st.session_state.chat_title,
                    "messages": st.session_state.messages.copy()
                }
            )

        st.session_state.messages = []



        st.rerun()

    st.divider()

    search_chat = st.text_input(
        "🔍 Search Chats",
        placeholder="Search by chat title..."
    )

    st.subheader("🕒 Recent Chats")

    if not st.session_state.chat_history:

        st.info("No chats yet")

    else:

        filtered_chats = [
            chat for chat in reversed(st.session_state.chat_history)
            if search_chat.lower() in chat["title"].lower()
        ]

        for i, chat in enumerate(filtered_chats):

            col1, col2 = st.columns([5, 1])

            with col1:

                if st.button(
                    f"📄 {chat['title']}",
                    key=f"history_{i}",
                    use_container_width=True
                ):

                    st.session_state.messages = chat["messages"].copy()
                    st.session_state.chat_title = chat["title"]


                    st.rerun()

            with col2:

                if st.button(
                    "🗑",
                    key=f"delete_{i}"
                ):

                    st.session_state.chat_history.pop(
                        len(st.session_state.chat_history) - 1 - i
                    )

                    st.rerun()


# -------------------------------
# Main Page Header
# -------------------------------

st.title("🤖 AI Document Q&A Assistant")

st.caption(
    "Upload PDF documents, explore their knowledge graph, "
    "and get AI-powered answers with source citations."
)

st.subheader(f"📂 {st.session_state.chat_title}")



# -------------------------------
# Knowledge Graph Visualization
# -------------------------------

if st.session_state.uploaded and hasattr(st.session_state, "knowledge_graph"):

    graph = st.session_state.knowledge_graph

    total_relationships = sum(
        len(data.get("relationships", []))
        for _, _, data in graph.edges(data=True)
    )

    with st.expander("🔗 View Knowledge Graph", expanded=False):

        if graph.number_of_nodes() > 0:

            dot = """
            digraph KnowledgeGraph {
                graph [
                    rankdir=LR,
                    splines=true,
                    overlap=false,
                    nodesep=0.6,
                    ranksep=1.0,
                    pad=0.4,
                    bgcolor="transparent"
                ];

                node [
                    shape=box,
                    style="rounded,filled",
                    fillcolor="#E8F1FA",
                    color="#527A9B",
                    fontname="Arial",
                    fontsize=12,
                    margin="0.18,0.12"
                ];

                edge [
                    color="#78909C",
                    fontname="Arial",
                    fontsize=10,
                    fontcolor="#455A64",
                    arrowsize=0.8
                ];
            """

            node_ids = {
                node: f"node_{i}"
                for i, node in enumerate(graph.nodes())
            }

            def escape_dot(value):
                return (
                    str(value)
                    .replace("\\", "\\\\")
                    .replace('"', '\\"')
                    .replace("\n", " ")
                )

            # Add all nodes
            for node, node_id in node_ids.items():
                label = escape_dot(node)
                dot += f'\n"{node_id}" [label="{label}"];'

            # Add relationships
            for subject, obj, data in graph.edges(data=True):
                for item in data.get("relationships", []):
                    relation = escape_dot(
                        item.get("relation", "related_to")
                    )

                    dot += (
                        f"\n{node_ids[subject]} -> {node_ids[obj]} "
                        f'[label="{relation}"];'
                    )

            dot += "\n}"

            st.graphviz_chart(dot, use_container_width=True)

            st.caption(
                f"Showing {graph.number_of_nodes()} entities and "
                f"{total_relationships} relationships."
            )

        else:
            st.info("No relationships found in the uploaded documents.")



# -------------------------------
# Dashboard
# -------------------------------

with st.container(border=True):

    st.subheader("📊 Document Dashboard")

    col1, col2, col3, col4 = st.columns(4)

    question_count = sum(
        1 for msg in st.session_state.messages
        if msg["role"] == "user"
    )

    col1.metric("📄 Documents", st.session_state.total_documents)
    col2.metric("📑 Pages", st.session_state.total_pages)
    col3.metric("🧩 Chunks", st.session_state.total_chunks)
    col4.metric("💬 Questions", question_count)
    if st.session_state.uploaded:
        with st.expander("🔎 Inspect All Indexed Chunks"):
            for chunk in st.session_state.vector_store.all_chunks:
                st.markdown(f"**{chunk['chunk_id']}**")
                st.write(chunk["text"])
                st.divider()

st.divider()

# -------------------------------
# RAG Retrieval Evaluation
# -------------------------------

if "evaluation_results" not in st.session_state:
    st.session_state.evaluation_results = None

if st.session_state.uploaded:

    with st.container(border=True):

        st.subheader("🧪 RAG Retrieval Evaluation")

        if st.button("▶ Run Benchmark Evaluation"):

            with st.spinner("Evaluating retrieval performance..."):

                try:
                    st.session_state.evaluation_results = evaluate_retrieval(
                        st.session_state.vector_store,
                        dataset_path="evaluation_dataset.json",
                        k=3
                    )

                except Exception as error:
                    st.error(f"Evaluation failed: {error}")

        if st.session_state.evaluation_results is not None:

            results = st.session_state.evaluation_results
            summary = results["summary"]

            st.markdown("**RRF — Before Reranking**")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Recall@3",
                f"{summary['rrf']['recall_at_k']:.2%}"
            )
            col2.metric(
                "Precision@3",
                f"{summary['rrf']['precision_at_k']:.2%}"
            )
            col3.metric(
                "MRR@3",
                f"{summary['rrf']['mrr_at_k']:.2%}"
            )

            st.markdown("**Cross-Encoder — After Reranking**")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Recall@3",
                f"{summary['reranked']['recall_at_k']:.2%}"
            )
            col2.metric(
                "Precision@3",
                f"{summary['reranked']['precision_at_k']:.2%}"
            )
            col3.metric(
                "MRR@3",
                f"{summary['reranked']['mrr_at_k']:.2%}"
            )

            st.caption(
                f"Benchmark questions evaluated: {results['total_questions']}"
            )

            st.subheader("📋 Detailed Evaluation Results")

            for item in results["results"]:

                with st.expander(f"{item['id']} — {item['question']}"):

                    st.markdown("**RRF — Before Reranking**")

                    col1, col2, col3 = st.columns(3)

                    col1.metric("Recall@3", f"{item['rrf']['recall_at_k']:.2%}")
                    col2.metric("Precision@3", f"{item['rrf']['precision_at_k']:.2%}")
                    col3.metric("MRR@3", f"{item['rrf']['mrr_at_k']:.2%}")

                    st.write("Retrieved Chunk IDs:", item["rrf_retrieved_ids"])

                    st.divider()

                    st.markdown("**Cross-Encoder — After Reranking**")

                    col1, col2, col3 = st.columns(3)

                    col1.metric("Recall@3", f"{item['reranked']['recall_at_k']:.2%}")
                    col2.metric("Precision@3", f"{item['reranked']['precision_at_k']:.2%}")
                    col3.metric("MRR@3", f"{item['reranked']['mrr_at_k']:.2%}")

                    st.write("Retrieved Chunk IDs:", item["reranked_retrieved_ids"])

# -------------------------------
# AI Document Insights
# -------------------------------

if st.session_state.document_insights:

    with st.expander("📊 AI Document Insights", expanded=True):

        st.markdown(st.session_state.document_insights)

st.divider()

# -------------------------------
# Previous Chat
# -------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        role = "👤 User" if message["role"] == "user" else "🤖 Assistant"

        timestamp = message.get("time", "")

        st.caption(f"{role} • {timestamp}")

        st.markdown(message["content"])

        if message["role"] == "assistant" and "sources" in message:

            with st.expander("📚 Retrieved Sources"):

                for source in message["sources"]:

                    if isinstance(source, dict):

                        st.markdown(
                            f"**📄 {source.get('filename','Document')}**"
                        )

                        st.caption(
                            f"Page {source.get('page','Unknown')}"
                        )
                        st.caption(f"Chunk ID: {source.get('chunk_id', 'Not available')}")

                        st.write(
                            source.get("text", "")
                        )

                    else:

                        st.write(source)

                    st.divider()
# -------------------------------
# Quick AI Actions
# -------------------------------

selected_prompt = None

actions_disabled = not st.session_state.uploaded

st.subheader("⚡ Quick AI Actions")

col1, col2, col3, col4, col5 = st.columns(5)

with col1:

    if st.button("📄 Summarize", disabled=actions_disabled, use_container_width=True):

        selected_prompt = "Summarize this document."

with col2:

    if st.button("💼 Extract Skills", disabled=actions_disabled, use_container_width=True):

        selected_prompt = (
            "List all technical and soft skills mentioned in this document."
        )

with col3:

    if st.button("❓ Interview Questions", disabled=actions_disabled, use_container_width=True):

        selected_prompt = (
            "Generate interview questions based on this document."
        )

with col4:

    if st.button("📌 Key Points", disabled=actions_disabled, use_container_width=True):

        selected_prompt = (
            "What are the important key points in this document?"
        )

with col5:

    if st.button("📝 Generate Quiz", disabled=actions_disabled, use_container_width=True):

        selected_prompt = (
            "Generate 5 quiz questions from this document."
        )

# -------------------------------
# Suggested Questions
# -------------------------------

if st.session_state.suggested_questions:

    st.subheader("💡 Suggested Questions")

    cols = st.columns(2)

    for i, q in enumerate(st.session_state.suggested_questions):

        with cols[i % 2]:

            if st.button(q, key=f"suggestion_{i}"):

                selected_prompt = q

user_question = st.chat_input(
    "Ask a question about your document...",
    disabled=not st.session_state.uploaded
)

question = selected_prompt if selected_prompt else user_question

st.divider()

# -------------------------------
# Chat Input
# -------------------------------

if question:



    if not st.session_state.uploaded:

        st.warning(
            "Please upload and process your PDF first."
        )

    else:

        current_time = datetime.now().strftime("%I:%M %p")

        st.session_state.messages.append(
            {
                "role": "user",
                "content": question,
                "time": current_time
            }
        )
        #st.rerun()

        with st.chat_message("user"):

            st.caption(f"👤 User • {current_time}")

            st.markdown(question)

        with st.spinner("🔍 Searching document..."):

            rewritten_question = rewrite_followup_question(
                question,
                st.session_state.messages[:-1]
            )

            sources = retrieve_chunks(
                st.session_state.vector_store,
                rewritten_question
            )

            graph_context = retrieve_graph_context(
                st.session_state.knowledge_graph,
                rewritten_question
            )
            with st.expander("🔍 Retrieved Graph Context"):
                for item in graph_context:
                    st.write(item)

        with st.spinner("🤖 Generating answer..."):

            answer = generate_answer(
                question,
                sources,
                st.session_state.messages,
                graph_context=graph_context
            )

            # Hallucination Detection
            verification_status, verification_details = verify_answer_grounding(
                question,
                answer,
                sources,
                graph_context=graph_context
            )


            # Display grounding verification result

            if verification_status == "SUPPORTED":
                st.success("✅ Answer is supported by retrieved context.")

            elif verification_status == "UNSUPPORTED":
                st.warning("⚠️ Answer contains potentially unsupported information.")

            elif verification_status == "NOT_FOUND_IN_CONTEXT":
                st.warning("⚠️ Answer information was not found in the retrieved context.")

            elif verification_status == "UNCERTAIN":
                st.warning("⚠️ Grounding verification is uncertain.")

            else:
                st.warning("⚠️ Grounding verification could not be completed.")

            # -------------------------------
            # Citation Verification
            # -------------------------------

            normalized_answer = re.sub(r"[*`]", "", answer).casefold()
            normalized_answer = " ".join(normalized_answer.split())

            verified = False

            for source in sources:
                if not isinstance(source, dict):
                    continue

                filename = source.get("filename")
                page = source.get("page")

                if filename is None or page is None:
                    continue

                filename_pattern = re.escape(str(filename).casefold())

                citation_pattern = (
                    filename_pattern
                    + r"\s*,\s*page\s*:?\s*"
                    + re.escape(str(page))
                    + r"\b"
                )

                if re.search(citation_pattern, normalized_answer):
                    verified = True
                    break

            if verified:
                st.success("✅ Citation reference matched a retrieved source.")
            else:
                st.warning(
                    "⚠️ No matching source citation found. "
                    "Please verify the answer using the retrieved sources."
                )


        assistant_time = datetime.now().strftime("%I:%M %p")

        # -------------------------------
        # Save Assistant Response
        # -------------------------------

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "sources": sources,
                "time": assistant_time
            }
        )

        # -------------------------------
        # Display Assistant Response
        # -------------------------------

        with st.chat_message("assistant"):

            st.caption(f"🤖 Assistant • {assistant_time}")

            placeholder = st.empty()

            streamed_text = ""

            for word in answer.split():

                streamed_text += word + " "

                placeholder.markdown(streamed_text)

                time.sleep(0.03)

            with st.expander("📚 Retrieved Sources"):

                for source in sources:

                    if isinstance(source, dict):

                        st.markdown(
                            f"**📄 {source.get('filename', 'Document')}**"
                        )

                        st.caption(
                            f"Page {source.get('page', 'Unknown')}"
                        )
                        st.caption(f"Chunk ID: {source.get('chunk_id', 'Not available')}")

                        st.write(
                            source.get("text", "")
                        )

                    else:

                        st.write(source)

                    st.divider()

                    # Automatically scroll to the latest chat response
        components.html(
            """
            <script>
                const messages = window.parent.document.querySelectorAll(
                    '[data-testid="stChatMessage"]'
                );

                if (messages.length > 0) {
                    messages[messages.length - 1].scrollIntoView({
                        behavior: "smooth",
                        block: "end"
                    });
                }
            </script>
            """,
            height=1
        )

# -------------------------------
# Download Chat
# -------------------------------

if st.session_state.messages:

    st.divider()

    st.subheader("💾 Export Chat")

    chat_history = ""

    for msg in st.session_state.messages:

        role = "👤 User" if msg["role"] == "user" else "🤖 Assistant"

        chat_history += f"{role}\n"
        chat_history += f"{msg['content']}\n"
        chat_history += "-" * 60 + "\n\n"

    col1, col2 = st.columns(2)

    with col1:

        st.download_button(
            "⬇ Download Chat (.txt)",
            data=chat_history,
            file_name="chat_history.txt",
            mime="text/plain",
            use_container_width=True
        )



    with col2:

        pdf_file = create_chat_pdf(
            st.session_state.messages
        )

        st.download_button(
            "📄 Download Chat (.pdf)",
            data=pdf_file,
            file_name="chat_history.pdf",
            mime="application/pdf",
            use_container_width=True
        )

    st.divider()
    st.caption(
        "Built with ❤️ using Streamlit • Google Gemini • "
        "Hybrid Search • Cross-Encoder Reranking • Knowledge Graph"
    )
