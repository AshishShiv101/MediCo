# server/modules/llm.py
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
import os
from dotenv import load_dotenv

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")


# --- feature-detect imports from different langchain versions ---
RetrievalQA = None
ConversationalRetrievalChain = None
create_retrieval_chain = None
create_stuff_documents_chain = None

# try langchain_community / older locations for RetrievalQA
try:
    from langchain_community.chains import RetrievalQA  # original path you used
except Exception:
    try:
        # try top-level langchain
        # older/newer langchain may export here
        from langchain.chains import RetrievalQA
    except Exception:
        RetrievalQA = None

# try ConversationalRetrievalChain (common modern fallback)
try:
    from langchain.chains import ConversationalRetrievalChain
except Exception:
    ConversationalRetrievalChain = None

# try the "create_retrieval_chain" + "create_stuff_documents_chain" factory approach
try:
    from langchain.chains import create_retrieval_chain
    # import the stuff combiners factory (location may vary by version)
    try:
        # newer layout
        from langchain.chains.combine_documents.stuff import create_stuff_documents_chain
    except Exception:
        # alternative path used in some versions
        from langchain.chains.combine_documents import create_stuff_documents_chain
except Exception:
    create_retrieval_chain = None
    create_stuff_documents_chain = None

# --- actual factory to produce a chain compatible with whatever is installed ---


def get_llm_chain(retriever):
    """
    Returns a retrieval QA chain compatible with multiple langchain versions.
    The returned object attempts to expose the typical call interface:
      result = chain({"query": "your question"})  # or chain.run(...)
    and (if supported) will include source documents under a key like "source_documents"
    or "source_documents" / "source_documents".
    """

    llm = ChatGroq(groq_api_key=GROQ_API_KEY, model_name="llama3-70b-8192")

    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template="""
        You are **MediBot**, an AI-powered assistant trained to help users understand medical documents and health-related questions.
        Your job is to provide clear, accurate, and helpful responses based **only on the provided context**.

         ---

🔍 **Context**:
{context}

🙋‍♂️ **User Question**:
{question}

---

    💬 **Answer**:
    - Respond in a calm, factual, and respectful tone.
    - Use simple explanations when needed.
    - If the context does not contain the answer, say: "I'm sorry, but I couldn't find relevant information in the provided documents."
    - Do NOT make up facts.
    - Do NOT give medical advice or diagnoses.
    """
    )

    # 1) If the original RetrievalQA is available, use the familiar constructor
    if RetrievalQA is not None:
        try:
            return RetrievalQA.from_chain_type(
                llm=llm,
                chain_type="stuff",
                retriever=retriever,
                chain_type_kwargs={"prompt": prompt},
                return_source_documents=True,
            )
        except Exception:
            # if something else fails here, fall through to other approaches
            pass

    # 2) If ConversationalRetrievalChain exists, use it (modern/convenient)
    if ConversationalRetrievalChain is not None:
        try:
            # Many versions of ConversationalRetrievalChain accept chain_type and chain_type_kwargs
            return ConversationalRetrievalChain.from_llm(
                llm=llm,
                retriever=retriever,
                return_source_documents=True,
                chain_type="stuff",
                chain_type_kwargs={"prompt": prompt},
            )
        except Exception:
            # If that signature isn't supported, try a simpler instantiation
            try:
                # some versions accept only (llm, retriever)
                return ConversationalRetrievalChain.from_llm(llm, retriever)
            except Exception:
                pass

    # 3) If create_retrieval_chain + create_stuff_documents_chain are available, assemble them
    if create_retrieval_chain is not None and create_stuff_documents_chain is not None:
        try:
            # create a "stuff" combiner chain using the prompt, then wrap it with the retriever
            # signature can vary across versions; this matches common variants
            stuff_chain = create_stuff_documents_chain(llm=llm, prompt=prompt)
            chain = create_retrieval_chain(
                retriever=retriever, combine_documents_chain=stuff_chain)
            # try to set attribute to request source docs when calling, if supported
            try:
                chain.return_source_documents = True
            except Exception:
                pass
            return chain
        except Exception:
            pass

    # If we get here, we couldn't construct a chain — raise helpful error
    raise ImportError(
        "Could not create a RetrievalQA/conversational retrieval chain: "
        "your installed LangChain layout doesn't expose RetrievalQA, ConversationalRetrievalChain, "
        "or create_retrieval_chain + create_stuff_documents_chain. "
        "Fix options:\n"
        " 1) Upgrade LangChain and related packages and adapt to the modern API:\n"
        "      pip install -U langchain langchain-core langchain-community\n"
        " 2) Or install a version that exposes RetrievalQA where your code expects it (may break other code):\n"
        "      pip install 'langchain<0.1.0'\n\n"
        "After upgrading, re-run and if you still see errors paste the output of:\n"
        "    pip show langchain langchain-core langchain-community\n"
        "so I can provide a targeted fix."
    )
