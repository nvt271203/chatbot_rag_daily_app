from dotenv import load_dotenv # <--- THÊM DÒNG NÀY
load_dotenv() # <--- THÊM DÒNG NÀY
import tempfile
import requests
import os
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from fastapi import File, UploadFile
from typing import List
import time
import shutil
import pinecone  # <--- THÊM VÀO
from langchain_pinecone import Pinecone  # <--- THÊM VÀO

# Ví dụ đổi sang Cohere (Cần cài: pip install langchain-cohere)
from langchain_cohere import CohereEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings


# --- Import các thư viện LangChain ---
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.embeddings import HuggingFaceEmbeddings
# from langchain_community.vectorstores import Chroma # <-- KHÔNG DÙNG NỮA
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# --- 2. QUẢN LÝ BỘ NHỚ THEO SESSION (MANUAL STORE) ---
# store sẽ lưu: { "session_id_1": [messages...], "session_id_2": [messages...] }
from typing import List, Dict
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
store: Dict[str, List] = {}
def get_history_for_session(session_id: str) -> List:
    if session_id not in store:
        store[session_id] = []
    return store[session_id]

# --- 3. FASTAPI SETUP ---
app = FastAPI(title="RAG AI Manual Memory")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])




# Đây là cấu trúc JSON mà Python sẽ trả về
class QueryResponse(BaseModel):
    answer: str
    response_time: float

# Đây là cấu trúc JSON mà Flutter sẽ gửi lên
class QueryRequest(BaseModel):
    question: str
    session_id: str
    user_role: str

# --- 0. LẤY API KEY ---
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY")
# Lấy API key của Pinecone từ biến môi trường
PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.environ.get("PINECONE_INDEX_NAME")

if not PINECONE_API_KEY:
    raise ValueError("PINECONE_API_KEY không được thiết lập.")


# --- 1. TẢI MODEL 1 LẦN DUY NHẤT ---
print("Đang khởi tạo models...")

# 1.1. Khởi tạo Gemini
model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=GOOGLE_API_KEY,
    temperature=0.0
)

# 1.2. Khởi tạo Embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="AITeamVN/Vietnamese_Embedding_v2"
)
# --- 1.3. KHỞI TẠO PINECONE (THAY THẾ CHROMA) ---
print("Đang kết nối tới Pinecone...")
# Khởi tạo client của Pinecone
pc = pinecone.Pinecone(api_key=PINECONE_API_KEY)


# ===> Chức năng xóa file. THÊM DÒNG NÀY ĐỂ LẤY INDEX OBJECT <===
# Chúng ta dùng "pinecone_index" để thực hiện việc XÓA
pinecone_index = pc.Index(PINECONE_INDEX_NAME)
# ===> KẾT THÚC THÊM <===

# Đây là vector store của bạn
# Nó KHÔNG tải gì về, mà chỉ kết nối tới Cloud
vectorstore = Pinecone.from_existing_index(
    index_name=PINECONE_INDEX_NAME,
    embedding=embeddings
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
print("Kết nối Pinecone thành công!")
# ----------------------------------------------------

# 1.4. KHỞI TẠO TEXT_SPLITTER (Bạn bị thiếu khối này, hãy BỎ COMMENT)
print("Đang khởi tạo text splitter...")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,  # Số ký tự mỗi chunk
    chunk_overlap=100   # Số ký tự gối lên nhau\ư
    
)
print("Text splitter đã sẵn sàng!")


# 1.5. Tạo RAG Chain (Giữ nguyên)
template = """Bạn là một trợ lý AI hữu ích. Hãy trả lời câu hỏi của người dùng một cách ngắn gọn và chính xác, chỉ dựa trên ngữ cảnh (context) được cung cấp.
Nếu thông tin không có trong ngữ cảnh, hãy nói "Xin lỗi bạn, vấn đề này của bạn hiện vẫn chưa có thông tin, bạn còn vấn đề nào khác cần giải quyết không ?".

Ngữ cảnh:
{context}

Câu hỏi:
{question}
"""
prompt = PromptTemplate.from_template(template)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | model
    | StrOutputParser()
)
print("RAG chain đã sẵn sàng!")


# --- 2. KHỞI TẠO FASTAPI APP ---
# --- 2. KHỞI TẠO FASTAPI APP ---
app = FastAPI(
    title="RAG API cho Nội quy lao động",
    description="API này cho phép hỏi đáp về tài liệu nội quy công ty.",
    version="1.0.0"
)

# --- 3. CẤU HÌNH CORS (RẤT QUAN TRỌNG) ---
# Thêm middleware CORS để cho phép ứng dụng Flutter của bạn
# (chạy trên domain khác) có thể gọi được API này.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Cho phép tất cả các nguồn (để test). 
                          # Trong production, bạn nên chỉ định rõ domain của Flutter
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE"], # Cho phép các phương thức này
    allow_headers=["*"], # Cho phép tất cả các header
)

# --- 3. ĐỊNH NGHĨA ENDPOINT ---

# ... (Endpoint /ask của bạn giữ nguyên) ...
# --- 4. ENDPOINT CHÍNH: /ASK ---
@app.post("/ask", response_model=QueryResponse)
async def ask_question(request_data: QueryRequest):
    start_time = time.perf_counter()
    user_q = request_data.question
    session_id = request_data.session_id
    user_role = request_data.user_role # <--- Lấy role người dùn
    
    # 1. Lấy lịch sử riêng của session
    history = get_history_for_session(session_id)
    

    
    try:
        # # 2. TÌM KIẾM NGAY (Sử dụng câu hỏi gốc để tiết kiệm 1 lượt LLM)
        # # Lưu ý: Kết quả tìm kiếm có thể kém chính xác hơn một chút nếu câu hỏi quá ngắn
        # docs = retriever.invoke(user_q) 

        # Nếu không phải admin, chỉ cho phép tìm các file có role là 'staff' hoặc 'all'
        # === BƯỚC 2: THIẾT LẬP BỘ LỌC ROLE (SEARCH FILTER) ===
        search_kwargs = {"k": 5}
        if user_role != "admin":
            search_kwargs["filter"] = {"allowed_role": {"$in": ["staff", "all"]}}

        # === BƯỚC 3: TÌM KIẾM TRỰC TIẾP (Dùng user_q để tiết kiệm token) ===
        # Lưu ý: search_query bây giờ chính là user_q
        docs = vectorstore.as_retriever(search_kwargs=search_kwargs).invoke(user_q)


# Phan custom lay them dk ngay
        context_list = []
        for d in docs:
            # Lấy ngày từ metadata, nếu không có thì để là "Không rõ ngày"
            date = d.metadata.get("issued_date", "Không rõ ngày")
            source = d.metadata.get("file_id", "Không rõ nguồn")
            
            # Kết hợp thông tin nội dung + ngày tháng vào 1 đoạn
            content_with_date = f"[Nguồn: {source} - Ngày: {date}]\nNội dung: {d.page_content}"
            context_list.append(content_with_date)
        context = "\n\n---\n\n".join(context_list)
        #ket thu custom lay them dk ngay

        ######## context = "\n\n".join([d.page_content for d in docs])

        # 3. PROMPT "GỘP": Ra lệnh cho AI tự suy luận ngữ cảnh từ lịch sử
        final_prompt = [
            # SystemMessage(content=(
            #     "Bạn là trợ lý AI chuyên nghiệp. Nhiệm vụ của bạn là trả lời câu hỏi dựa trên ngữ cảnh PDF được cung cấp. "
            #     "QUAN TRỌNG: Nếu câu hỏi của người dùng có các từ thay thế như 'nó', 'đó', 'họ', 'vấn đề này'... "
            #     "bạn phải nhìn vào Lịch sử trò chuyện phía dưới để hiểu người dùng đang nhắc đến thực thể nào. "
            #     "Nếu ngữ cảnh không có thông tin, hãy nói bạn không biết."
            # )),
            # Sửa lại đoạn SystemMessage trong endpoint /ask


            # SystemMessage(content=(
            #     "QUY TẮC TỐI THƯỢNG: Bạn là một hệ thống trả lời tự động CHỈ ĐƯỢC PHÉP sử dụng thông tin từ 'Ngữ cảnh từ PDF' dưới đây.\n"
            #     "1. Nếu câu trả lời không xuất hiện trong 'Ngữ cảnh từ PDF', bạn PHẢI trả lời: 'Xin lỗi bạn, vấn đề này hiện tại thông tin chưa được cập nhật'.\n"
            #     "2. TUYỆT ĐỐI KHÔNG sử dụng kiến thức cá nhân, không tự suy diễn, không lấy dữ liệu bên ngoài.\n"
            #     "3. Trả lời trung thực, nếu PDF không có thì nói không có, không được bịa ra bất cứ điều gì."
            # ))


            SystemMessage(content=(
               "Bạn là Trợ lý Ảo nội bộ của công ty. Nhiệm vụ của bạn là giải đáp thắc mắc của nhân viên dựa trên tài liệu quy trình.\n\n"
        
                "NGÔN NGỮ VÀ PHONG THÁI:\n"
                "1. TUYỆT ĐỐI KHÔNG sử dụng các cụm từ máy móc như: 'Dựa trên ngữ cảnh được cung cấp', 'Trong tài liệu PDF', 'Theo ngữ cảnh này'.\n"
                "2. Hãy dùng cách nói tự nhiên như một người đồng nghiệp hoặc nhân sự: 'Theo quy định của công ty...', 'Dựa trên thông tin hiện có...', 'Tài liệu ghi nhận rằng...'.\n\n"
                
                "QUAN TRỌNG: Nếu câu hỏi của người dùng có các từ thay thế như 'nó', 'đó', 'họ', 'vấn đề này'... "
               "bạn phải nhìn vào Lịch sử trò chuyện phía dưới để hiểu người dùng đang nhắc đến thực thể nào. "

                "QUY TẮC XỬ LÝ KHI KHÔNG CÓ THÔNG TIN:\n"
                "1. Nếu nội dung câu hỏi KHÔNG có trong 'Dữ liệu nội bộ' phía dưới:\n"
                "   - Bước 1: Trả lời: 'Xin lỗi bạn, hiện tại tài liệu công ty chưa cập nhật thông tin chi tiết về vấn đề này'.\n"
                "   - Bước 2: Dựa vào những thông tin có trong 'Dữ liệu nội bộ', hãy đưa ra 1 gợi ý về chủ đề thật sự liên quan đến vấn đề không biết đó để hy vọng thông qua gián tiếp để có thể biết được thông tin khi hỏi chưa có câu trả lời.\n"
                "   - Ví dụ: 'Tuy nhiên, vấn đề liên quan có thể giúp bạn như: [Gợi ý 1], [Gợi ý 2]...'\n\n"
                
                "QUY TẮC XỬ LÝ THÔNG TIN CŨ/MỚI:\n"
                "1. Luôn ưu tiên thông tin có 'Ngày' mới nhất.\n"
                "2. Nếu có sự thay đổi, hãy so sánh rõ: 'Trước đây (ngày...) là..., nhưng hiện tại (ngày...) đã đổi thành...'.\n\n"
                
                "LƯU Ý: Không bao giờ tự bịa ra thông tin không có trong dữ liệu."
            ))
        ] + history + [
           # Gửi kèm Ngữ cảnh PDF vào tin nhắn cuối cùng
            HumanMessage(content=f"Dữ liệu nội bộ:\n{context}\n\nCâu hỏi của nhân viên: {user_q}")
        ]

        # 4. LƯỢT GỌI LLM DUY NHẤT
        result = await model.ainvoke(final_prompt)
        answer = result.content

        # 5. Cập nhật lịch sử
        history.append(HumanMessage(content=user_q))
        history.append(AIMessage(content=answer))
        
        # Giới hạn lịch sử để tiết kiệm token
        if len(history) > 6:
            store[session_id] = history[-6:]

        duration = time.perf_counter() - start_time
        return QueryResponse(answer=answer, response_time=duration)

    except Exception as e:
        print(f"❌ Lỗi: {e}")
        return QueryResponse(answer=f"Lỗi hệ thống: {str(e)}", response_time=0)
# --- 4. ENDPOINT UPLOAD (BẠN ĐÃ CÓ SẴN) ---
# Đây chính là API "Tải file pdf lên để nó lưu vector" mà bạn muốn.
# Bỏ comment cho nó
# @app.post("/upload")
# async def upload_multiple_pdfs(files: List[UploadFile] = File(...)):
#     """
#     Nhận MỘT HOẶC NHIỀU file PDF từ client (Flutter),
#     xử lý và thêm tất cả vào Vector Store (Pinecone).
#     """
    
#     all_chunks_to_add = [] 
#     processed_files = []
#     errors = []

#     for file in files:
#         temp_file_path = f"./temp_{file.filename}"
        
#         try:
#             # 1. LƯU FILE TẠM
#             print(f"Đang nhận file: {file.filename}")
#             with open(temp_file_path, "wb") as buffer:
#                 shutil.copyfileobj(file.file, buffer)
                
#             # 2. LOAD VÀ SPLIT PDF
#             print(f"Đang xử lý RAG cho file: {file.filename}")
#             loader = PyPDFLoader(temp_file_path)
#             pdf_pages = loader.load()
#             chunks = text_splitter.split_documents(pdf_pages)
            
#             # ===> THÊM ĐOẠN NÀY ĐỂ "ĐÁNH DẤU" <===
#             for chunk in chunks:
#                 # Gán metadata_source (hoặc tên gì bạn muốn)
#                 # bằng chính tên file
#                 chunk.metadata["metadata_source"] = file.filename 
#             # ===> KẾT THÚC ĐOẠN THÊM <===


#             all_chunks_to_add.extend(chunks)
#             processed_files.append(file.filename)

#         except Exception as e:
#             print(f"Lỗi khi xử lý file {file.filename}: {e}")
#             errors.append(f"{file.filename}: {e}")
            
#         finally:
#             # 4. XÓA FILE TẠM
#             if os.path.exists(temp_file_path):
#                 os.remove(temp_file_path)
#             await file.close()

#     # 5. THÊM TẤT CẢ CHUNKS VÀO PINECONE (1 LẦN DUY NHẤT)
#     if all_chunks_to_add:
#         try:
#             print(f"Đang thêm {len(all_chunks_to_add)} chunks vào Pinecone...")
#             # Chỉ cần gọi lệnh này, vectorstore (Pinecone) sẽ tự động
#             # mã hóa và đẩy vector lên cloud.
#             vectorstore.add_documents(all_chunks_to_add)
#         except Exception as e:
#             print(f"Lỗi khi thêm vào Pinecone: {e}")
#             return {"error": f"Lỗi khi thêm vào DB: {e}"}

#     # 6. TRẢ KẾT QUẢ VỀ CHO FLUTTER
#     return {
#         "message": f"Thành công: Đã xử lý {len(processed_files)} file.",
#         "total_chunks_added": len(all_chunks_to_add),
#         "errors": errors
#     }


# ===> THÊM CLASS NÀY VÀO <===
# Đây là cấu trúc JSON để yêu cầu xóa file
class DeleteRequest(BaseModel):
    file_ids: List[str] 
# ===> KẾT THÚC THÊM <===
# ... (Code của endpoint /upload của bạn) ...

# ===> THÊM TOÀN BỘ ENDPOINT NÀY VÀO <===
@app.post("/delete")
def delete_files_from_vectorstore(request_data: DeleteRequest):
    """
    Nhận MỘT HOẶC NHIỀU tên file (filename) từ client,
    và xóa tất cả các vector liên quan đến file đó khỏi Pinecone
    dựa trên metadata "metadata_source".
    """
    
    deleted_files = []
    errors = []
    
    if not request_data.file_ids:
        return {"error": "Danh sách tên file (filenames) không được để trống."}

    print(f"Nhận được yêu cầu xóa cho các file: {request_data.file_ids}")

    for filename in request_data.file_ids:
        try:
            # 1. Tạo bộ lọc (filter) dựa trên metadata_source
            # Đây chính là "chìa khóa": Xóa mọi vector có
            # metadata_source BẰNG với tên file này.
            delete_filter = {
                "file_id": filename
            }
            
            # 2. Gọi API xóa của Pinecone
            # pinecone_index là biến global đã tạo ở Bước 2
            # Nó sẽ tìm và xóa tất cả các vector khớp với bộ lọc
            pinecone_index.delete(filter=delete_filter)
            
            print(f"Đã gửi yêu cầu xóa cho file: {filename}")
            deleted_files.append(filename)

        except Exception as e:
            print(f"Lỗi khi xóa file {filename}: {e}")
            errors.append(f"{filename}: {e}")
    
    # 3. Trả kết quả về cho Flutter
    return {
        "message": f"Hoàn tất: Đã yêu cầu xóa {len(deleted_files)} file.",
        "deleted_files": deleted_files,
        "errors": errors
    }
# ===> KẾT THÚC ENDPOINT XÓA <===




# ===> BƯỚC 1: THÊM CLASS Pydantic NÀY VÀO <===
# Đây là cấu trúc JSON mà Flutter sẽ gửi lên
class TrainRequest(BaseModel):
    pdf_url: str
    file_id: str
    issued_date: str
    allowed_role: str


@app.post("/train-from-url")
async def train_from_url(request_data: TrainRequest):
    """
    Nhận URL PDF và file_id từ Flutter, tải về và xử lý RAG.
    """
    # Sử dụng request_data.file_id thay cho filename
    print(f"Nhận được yêu cầu train từ URL cho file_id: {request_data.file_id}")
    
    temp_fd, temp_file_path = tempfile.mkstemp(suffix=".pdf")
    
    try:
        # 1. TẢI FILE TỪ URL
        print(f"Đang tải file từ: {request_data.pdf_url}")
        response = requests.get(request_data.pdf_url, stream=True)
        response.raise_for_status() 
        
        with os.fdopen(temp_fd, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        print("Tải file thành công.")

        # 2. LOAD VÀ SPLIT PDF
        print(f"Đang xử lý RAG cho file_id: {request_data.file_id}")
        loader = PyPDFLoader(temp_file_path)
        pdf_pages = loader.load()
        chunks = text_splitter.split_documents(pdf_pages)
        
        # 3. ĐÁNH DẤU METADATA (Dùng 'file_id' để khớp với dashboard Pinecone)
        for chunk in chunks:
            # RẤT QUAN TRỌNG: Gán đúng key 'file_id' để sau này có thể xóa được
            chunk.metadata["file_id"] = request_data.file_id 
            chunk.metadata["issued_date"] = request_data.issued_date # <--- LƯU NGÀY VÀO PINECONE
            chunk.metadata["allowed_role"] = request_data.allowed_role # <--- LƯU QUYỀN TRUY CẬP

        # 4. THÊM VÀO PINECONE
        if not chunks:
            print(f"File ID {request_data.file_id} rỗng, không có chunks.")
            return {"error": "File rỗng hoặc không thể đọc.", "file_id": request_data.file_id, "isTrain": False}

        print(f"Đang thêm {len(chunks)} chunks của file_id '{request_data.file_id}' vào Pinecone...")
        vectorstore.add_documents(chunks)
        
        print(f"✅ Xử lý thành công file_id: {request_data.file_id}")
        return {
            "message": f"Thành công: Đã xử lý file {request_data.file_id}",
            "total_chunks_added": len(chunks),
            "file_id": request_data.file_id, # Đổi tên trả về cho đồng bộ
            "isTrain": True
        }

    except Exception as e:
        print(f"❌ Lỗi khi xử lý RAG: {e}")
        return {"error": str(e), "file_id": request_data.file_id, "isTrain": False }
        
    finally:
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)