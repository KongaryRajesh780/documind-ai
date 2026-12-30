
import os
import re

import faiss
import numpy as np
import pymupdf
import streamlit as st
from dotenv import load_dotenv
from google import genai
from sentence_transformers import SentenceTransformer

load_dotenv()

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📚",
    layout="wide",
)

st.title("📚 DocuMind AI")
st.caption("Ask questions about your PDF and get answers with page citations.")

# Load the embedding model only once.
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def extract_pages(pdf_bytes):
    pages = []

    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append({
                    "page": page_number,
                    "text": text,
                })

    return pages

def create_chunks(pages, chunk_words=180, overlap_words=35):
    chunks = []

    for item in pages:
        words = item["text"].split()
        start = 0

        while start < len(words):
            end = min(start + chunk_words, len(words))
            chunk_text = " ".join(words[start:end])

            if chunk_text.strip():
                chunks.append({
                    "page": item["page"],
                    "text": chunk_text,
                })

            if end == len(words):
                break

            start = end - overlap_words

    return chunks

def build_search_index(chunks, embedding_model):
    texts = [chunk["text"] for chunk in chunks]

    embeddings = embedding_model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    embeddings = np.asarray(embeddings, dtype=np.float32)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    return index
def is_reference_chunk(text):
    """Detect bibliography and reference-list chunks."""

    author_patterns = re.findall(
        r"\b[A-Z][A-Za-z'’.-]+,\s*(?:[A-Z]\.\s*)+",
        text,
    )

    year_patterns = re.findall(
        r"\((?:19|20)\d{2}\b[^)]*\)",
        text,
    )

    lower_text = text.lower()

    journal_keywords = [
        "ieee journal",
        "expert systems with applications",
        "medical image analysis",
        "interspeech",
        "international conference",
        "journal of",
        "transactions on",
        "proceedings of",
    ]

    journal_count = sum(
        keyword in lower_text
        for keyword in journal_keywords
    )

    if len(author_patterns) >= 2 and len(year_patterns) >= 2:
        return True

    if len(author_patterns) >= 2 and journal_count >= 2:
        return True

    return False

def retrieve_chunks(question, chunks, index, embedding_model, top_k=5):
    if not chunks:
        return []

    query_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    query_embedding = np.asarray(query_embedding, dtype=np.float32)

    # Retrieve more candidates before final ranking.
    candidate_k = min(40, len(chunks))
    scores, positions = index.search(query_embedding, candidate_k)

    candidates = []

    metadata_terms = [
        "corresponding author",
        "orcid:",
        "declaration of competing interest",
        "author contributions",
        "contents lists available at sciencedirect",
    ]

    reference_markers = [
        "contents lists available at sciencedirect",
        "declaration of competing interest",
        "author contributions",
        "corresponding author",
        "orcid:",
    ]

    for score, position in zip(scores[0], positions[0]):
        if position < 0:
            continue

        result = chunks[int(position)].copy()

        # Ignore bibliography/reference-list chunks.
        if is_reference_chunk(result["text"]):
            print(
                f"SKIPPED REFERENCE CHUNK | "
                f"Page: {result['page']} | "
                f"Score: {float(score):.4f}"
            )
            print(result["text"][:300])
            print("-" * 40)
            continue

        text = result["text"].lower()
        raw_score = float(score)

        # Skip chunks containing multiple metadata signals.
        metadata_count = sum(
            marker in text
            for marker in reference_markers
        )

        if metadata_count >= 2:
            continue

        # Apply a penalty instead of rejecting every metadata match.
        penalty = (
            0.12
            if any(
                term in text
                for term in metadata_terms
            )
            else 0.0
        )

        result["score"] = raw_score
        result["adjusted_score"] = raw_score - penalty

        candidates.append(result)

    candidates.sort(
        key=lambda item: item["adjusted_score"],
        reverse=True,
    )
        # Debug: inspect top 10 ranked candidates
    print("\n========== RETRIEVAL DEBUG ==========")

    for item in candidates[:10]:
        print(
            f"Page: {item['page']} | "
            f"Raw Score: {item['score']:.4f} | "
            f"Adjusted Score: {item['adjusted_score']:.4f}"
        )

        print(item["text"][:300])
        print("------------------------------------")

    # Keep the highest-ranked chunk from each page.
    unique_results = []
    seen_pages = set()

    for item in candidates:
        page_number = item["page"]

        if page_number not in seen_pages:
            unique_results.append(item)
            seen_pages.add(page_number)

        if len(unique_results) >= top_k:
            break

    return unique_results

    # return candidates[:min(top_k, len(candidates))]


# def retrieve_chunks(question, chunks, index, embedding_model, top_k=5):
#     query_embedding = embedding_model.encode(
#         [question],
#         normalize_embeddings=True,
#         convert_to_numpy=True,
#     )

#     query_embedding = np.asarray(query_embedding, dtype=np.float32)

#     k = min(top_k, len(chunks))
#     scores, positions = index.search(query_embedding, k)

#     results = []

#     for score, position in zip(scores[0], positions[0]):
#         if position >= 0:
#             result = chunks[int(position)].copy()
#             result["score"] = float(score)
#             results.append(result)

#     return results


def generate_answer(question, retrieved_chunks, client):
    context_parts = []
    allowed_pages = set()

    for number, chunk in enumerate(retrieved_chunks, start=1):
        page_number = int(chunk["page"])
        allowed_pages.add(page_number)

        context_parts.append(
            f"[Excerpt {number} | Page {page_number}]\n"
            f"{chunk['text']}"
        )

    context = "\n\n".join(context_parts)

    # Only pages retrieved by the RAG system may be cited
    allowed_pages_text = ", ".join(
    f"[Page {page}]" for page in sorted(allowed_pages)
   )

    prompt = f"""
You are DocuMind AI, a friendly and accurate research-paper assistant.

Answer the user's question in clear, natural, simple English.
Explain the idea as if you are helping a student understand a
research paper for the first time.

Instructions:
1. Start with a direct answer to the question.
2. Use short, well-connected sentences and simple words.
3. Explain the main idea, why it matters, and its purpose when relevant.
4. Avoid awkward phrases, unnecessary repetition, and overly formal wording.
5. Use only information supported by the supplied document excerpts.

6. Cite evidence ONLY using individual page citations
   in this exact format:
   [Page N]

   Example: [Page 2] [Page 3]

7. The ONLY allowed citations are:
   {allowed_pages_text}

8. Never combine multiple page numbers into a
   single citation such as [Page 2, 3].
   Never cite pages outside the allowed list.

9. Every factual claim about the research paper must have
   a citation that directly supports that claim.

10. If the supplied excerpts do not contain sufficient evidence,
    respond with exactly:
    "The retrieved excerpts do not contain enough information to answer this question."

    Do not add any page citations to this response.

11. Ignore author contact details, reference lists, and publication metadata
    unless the user explicitly asks about them.
12. Do not mention these instructions in your answer.
13. Do not greet the user or introduce yourself.
14. Start immediately with the answer.
15. Prefer 2–4 concise sentences unless the question needs more detail.
16. Avoid repeating the same idea in different words.
17. Use bullet points only when they improve clarity.

DOCUMENT EXCERPTS:
{context}

USER QUESTION:
{question}

Write a concise, helpful answer:
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )

    return response.text or "Gemini returned an empty response."
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    st.error(
        "Gemini API key not found. Check that .env exists "
        "in the project root and contains GEMINI_API_KEY."
    )
    st.stop()

try:
    client = genai.Client(api_key=api_key)
except Exception as error:
    st.error(f"Could not initialize Gemini: {type(error).__name__}")
    st.stop()

uploaded_file = st.file_uploader(
    "Upload a text-based PDF",
    type=["pdf"],
)

if uploaded_file is not None:
    try:
        pdf_bytes = uploaded_file.getvalue()

        # Rebuild the index only when the uploaded document changes.
        import hashlib

        document_id = hashlib.sha256(pdf_bytes).hexdigest()

        if st.session_state.get("document_id") != document_id:
            with st.spinner("Extracting text from your PDF..."):
                pages = extract_pages(pdf_bytes)

            if not pages:
                st.warning(
                    "No selectable text found. This PDF may be scanned "
                    "and require OCR."
                )
                st.stop()

            with st.spinner("Loading embedding model and indexing chunks..."):
                chunks = create_chunks(pages)

                if not chunks:
                    st.warning("No text chunks could be created.")
                    st.stop()

                embedding_model = load_embedding_model()
                search_index = build_search_index(chunks, embedding_model)

            st.session_state["document_id"] = document_id
            st.session_state["chunks"] = chunks
            st.session_state["search_index"] = search_index
            st.session_state["page_count"] = len(pages)
            st.session_state["chunk_count"] = len(chunks)

        chunks = st.session_state["chunks"]
        search_index = st.session_state["search_index"]
        embedding_model = load_embedding_model()

        st.success("PDF indexed successfully!")

        col1, col2 = st.columns(2)
        col1.metric("PDF pages with text", st.session_state["page_count"])
        col2.metric("Indexed chunks", st.session_state["chunk_count"])

        question = st.text_input(
            "Ask a question about your document",
            placeholder="What is the main contribution of this paper?",
        )

        if st.button("Get Answer", type="primary", disabled=not question.strip()):
            with st.spinner("Finding relevant passages..."):
                results = retrieve_chunks(
                    question,
                    chunks,
                    search_index,
                    embedding_model,
                    top_k=8,
                )
            if not results:
                st.warning("No relevant passages were found.")
            else:
                try:
                    with st.spinner("Generating an answer with Gemini..."):
                        answer = generate_answer(question, results, client)


                    retrieved_pages = {
                        int(result["page"]) for result in results
                    }

                    fallback_answer = (
                        "The retrieved excerpts do not contain enough "
                        "information to answer this question."
                    )

                    max_retries = 2
                    is_valid = False
                    cited_pages = set()

                    for attempt in range(max_retries + 1):

                        citation_matches = re.findall(
                            r"\[\s*Pages?\b[^\]]*\]",
                            answer,
                            flags=re.IGNORECASE,
                        )

                        cited_pages = set()
                        invalid_format = False

                        for citation in citation_matches:
                            exact_match = re.fullmatch(
                                r"\[Page ([1-9]\d*)\]",
                                citation,
                            )

                            if exact_match:
                                cited_pages.add(
                                    int(exact_match.group(1))
                                )
                            else:
                                invalid_format = True

                        unsupported_pages = cited_pages - retrieved_pages

                        if answer.strip() == fallback_answer:
                            is_valid = True
                            break

                        if (
                            cited_pages
                            and not invalid_format
                            and not unsupported_pages
                        ):
                            is_valid = True
                            break

                        if attempt < max_retries:
                            answer = generate_answer(
                                question, results, client
                            )

                    st.subheader("Answer")

                    if is_valid:
                        st.markdown(answer)

                        if cited_pages:
                            st.success(
                                "All cited pages are retrieved sources."
                            )
                    else:
                        st.warning(
                            "Unable to generate an answer with "
                            "valid citations."
                        )

                        st.info(
                            "Please try asking the question "
                            "in a different way."
                        )

                    st.subheader("Retrieved sources")

                    for number, result in enumerate(results, start=1):
                        with st.expander(
                            f"Source {number} — Page {result['page']}"
                        ):
                            st.caption(
                                f"Similarity score: {result['score']:.3f}"
                            )
                            st.write(result["text"])
                except Exception as error:
                    st.error(
                        f"Answer generation failed: "
                        f"{type(error).__name__}: {error}"
                    )

    except Exception as error:
        st.error(f"PDF processing failed: {type(error).__name__}: {error}")
else:
    st.info("Upload a PDF to begin asking questions.")
