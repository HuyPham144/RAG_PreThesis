import streamlit as st
import os
import tempfile
import requests

from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.embeddings import HuggingFaceEmbeddings

HCMIU_URLS = [
    "https://www.hcmiu.edu.vn",
    "https://student.hcmiu.edu.vn",
    "https://daa.hcmiu.edu.vn"
]

def load_webpage(url):
    try:
        headers = {"User-Agent": "Mozilla/5.0"}

        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")

        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()

        text = soup.get_text()
        return text

    except Exception as e:
        print(e)
        return None

# =========================
# GEMINI API KEY
# =========================
GEMINI_API_KEY = "AIzaSyC6fgBS6i4kjfCmtUJZSuRXWL3MM6DDiGg"
os.environ["GOOGLE_API_KEY"] = GEMINI_API_KEY

# =========================
# GIAO DIỆN STREAMLIT
# =========================
st.set_page_config(
    page_title="HCMIU Advising Chatbot",
    page_icon="🎓"
)

st.title("🎓 Demo Chatbot Tư vấn Học vụ HCMIU")

# =========================
# SIDEBAR
# =========================
with st.sidebar:
    st.header("Nạp data tại đây: ")

    uploaded_file = st.file_uploader(
        "Upload tài liệu PDF (VD: Sổ tay sinh viên)",
        type="pdf",
        accept_multiple_files=False
    )
    website_url = st.text_input(
        "Hoặc nhập URL website"
    )
    summarize_web = st.button(
        "📄 Upload link website"
    )

# =========================
# SESSION STATE
# =========================
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "web_loaded" not in st.session_state:
    st.session_state.web_loaded = False


# =========================
# XỬ LÝ PDF
# =========================
if uploaded_file and st.session_state.vector_store is None:

    with st.spinner("Đang xử lý tài liệu và tạo Vector Database..."):

        # Lưu file tạm
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as temp_file:
            temp_file.write(uploaded_file.read())
            temp_path = temp_file.name

        # Load PDF
        loader = PyPDFLoader(temp_path)
        docs = loader.load()

        # Chunking
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        splits = text_splitter.split_documents(docs)

        # Embedding model tiếng Việt
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )

        # Tạo FAISS
        vector_store = FAISS.from_documents(
            splits,
            embeddings
        )

        st.session_state.vector_store = vector_store

        st.success(
            "Đã nạp tài liệu thành công. Bạn có thể bắt đầu đặt câu hỏi."
        )

 # XU LY LINK======
if (
    website_url
    and not st.session_state.web_loaded
        ):
        with st.spinner("Đang tải website..."):
            webpage_text = load_webpage(
            website_url
        )

        if webpage_text:

            docs = [
                Document(
                    page_content=webpage_text,
                    metadata={
                        "source": website_url
                    }
                )
            ]

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )

            splits = splitter.split_documents(
                docs
            )

            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
            )

            vector_store = FAISS.from_documents(
                splits,
                embeddings
            )

            st.session_state.vector_store = vector_store

            st.session_state.web_loaded = True

            st.success(
                "Đã nạp website thành công."
            )

# =========================
# HIỂN THỊ CHAT HISTORY
# =========================
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# =========================
# CHAT INPUT
# =========================
user_query = st.chat_input(
    "Nhập câu hỏi của bạn..."
)

if user_query:

    if st.session_state.vector_store is None:
        st.error(
            "Vui lòng upload tài liệu PDF trước khi đặt câu hỏi."
        )

    else:

        # Hiển thị câu hỏi
        with st.chat_message("user"):
            st.markdown(user_query)

        st.session_state.chat_history.append(
            {
                "role": "user",
                "content": user_query
            }
        )

        # =========================
        # PROMPT
        # =========================
        system_prompt = """
        Bạn là trợ lý học vụ của Đại học Quốc Tế - ĐHQG TP.HCM (HCMIU).

        Nguồn thông tin:

        1. Context được truy xuất từ website HCMIU.
        2. Kiến thức và khả năng suy luận của bạn.
        3. Có thể sử dụng tiếng anh nếu người hỏi sử dụng tiếng anh

        Nguyên tắc:

        - Nếu câu hỏi liên quan đến quy định, học vụ,
          môn học, học phí, tốt nghiệp:
          ưu tiên thông tin từ Context.

        - Nếu Context không có:
          được phép sử dụng kiến thức chung.

        - Nếu người dùng hỏi:
          + ý kiến
          + nhận xét
          + đánh giá
          + dự đoán
          + xu hướng
          + tư vấn

          hãy phân tích và đưa ra quan điểm.

        - Luôn ghi rõ khi nội dung là nhận định
          hoặc suy luận.

        Context:
        {context}
        """

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                ("human", "{input}")
            ]
        )

        # =========================
        # GEMINI
        # =========================
        llm = ChatGoogleGenerativeAI(
            model="gemini-3.1-flash-lite",
            temperature=0,
            google_api_key=GEMINI_API_KEY
        )

        # =========================
        # RETRIEVER
        # =========================
        retriever = st.session_state.vector_store.as_retriever(
            search_kwargs={"k": 4}
        )

        question_answer_chain = create_stuff_documents_chain(
            llm,
            prompt
        )

        rag_chain = create_retrieval_chain(
            retriever,
            question_answer_chain
        )

        # =========================
        # GENERATE ANSWER
        # =========================
        with st.chat_message("assistant"):

            with st.spinner("Đang tìm kiếm thông tin..."):

                response = rag_chain.invoke(
                    {
                        "input": user_query
                    }
                )

                answer = response["answer"]

                st.markdown(answer)

                # Hiển thị nguồn
                with st.expander(
                        "📚 Xem nguồn trích dẫn"
                ):

                    for doc in response["context"]:

                        if "page" in doc.metadata:
                            st.write(
                                f"PDF trang {doc.metadata['page']}"
                            )

                        if "source" in doc.metadata:
                            st.write(
                                f"Website: {doc.metadata['source']}"
                            )

                        st.write(
                            doc.page_content[:300]
                        )

                    for i, doc in enumerate(response["context"], start=1):

                        page = doc.metadata.get(
                            "page",
                            "N/A"
                        )

                        st.markdown(
                            f"**Nguồn {i} - Trang {page + 1 if isinstance(page, int) else page}:**"
                        )

                        st.write(
                            doc.page_content[:500] + "..."
                        )

        st.session_state.chat_history.append(
            {
                "role": "assistant",
                "content": answer
            }
        )