from __future__ import annotations

import streamlit as st
from pathlib import Path

from core.config import get_config
from services.ingestion import load_and_split
from services.vectorstore import index_documents, similarity_search
from services.agent import build_graph, RAGState
from ui.admin_ui import admin_page


def app():
    st.set_page_config(page_title="RAG LangGraph App", page_icon="🤖")
    
    # Sidebar navigation
    st.sidebar.title("🤖 RAG Navigator")
    page = st.sidebar.radio(
        "Chọn trang:",
        ["📝 Q&A", "🔧 Quản lý"],
        index=0
    )
    
    if page == "🔧 Quản lý":
        admin_page()
        return
    
    # Main Q&A page
    st.title("RAG Q&A với LangChain + LangGraph + Qdrant")

    cfg = get_config()

    with st.expander("Cấu hình"):
        st.write(
            {
                "Qdrant": cfg.qdrant_url,
                "Collection": cfg.qdrant_collection,
                "Embedding": cfg.embedding_model,
                "LLM": cfg.openai_model,
            }
        )

    st.subheader("Tải lên tài liệu")
    uploaded_files = st.file_uploader(
        "Chọn file (.pdf, .docx, .txt, .md)",
        accept_multiple_files=True,
        type=["pdf", "docx", "txt", "md"],
    )

    if uploaded_files and st.button("Nạp & Lập chỉ mục"):
        total = 0
        total_files = len(uploaded_files)
        
        with st.spinner("Đang xử lý tài liệu..."):
            try:
                items = []
                processing_info = []
                
                for f in uploaded_files:
                    file_ext = f.name.lower().split('.')[-1]
                    file_bytes = f.read()
                    
                    try:
                        # Simple processing without router
                        chunks = load_and_split(
                            f.name,
                            file_bytes,
                            chunk_size=cfg.chunk_size,
                            chunk_overlap=cfg.chunk_overlap,
                        )
                        
                        items.extend(chunks)
                        
                        processing_info.append({
                            'name': f.name,
                            'type': file_ext.upper(),
                            'chunks': len(chunks),
                            'size': f.size,
                            'status': 'success'
                        })
                        
                    except Exception as e:
                        st.error(f"Lỗi xử lý file {f.name}: {str(e)}")
                        processing_info.append({
                            'name': f.name,
                            'type': file_ext.upper(),
                            'chunks': 0,
                            'size': f.size,
                            'status': 'error',
                            'error': str(e)
                        })
                
                # Index tất cả chunks
                if items:
                    total = index_documents(items)
                    
                    # Hiển thị kết quả
                    st.success(f"🎉 Đã xử lý {total_files} files và lập chỉ mục {total} chunks")
                    
                    # Bảng thông tin xử lý
                    if processing_info:
                        st.subheader("📊 Chi tiết xử lý")
                        
                        for info in processing_info:
                            st.markdown(f"### 📄 {info['name']}")
                            
                            col1, col2, col3, col4 = st.columns(4)
                            with col1:
                                st.metric("File Type", info['type'])
                            with col2:
                                st.metric("Chunks", info['chunks'])
                            with col3:
                                st.metric("Size", f"{info['size']/1024:.1f} KB")
                            with col4:
                                if info['status'] == 'success':
                                    st.success("✅ Success")
                                else:
                                    st.error("❌ Error")
                            
                            if info['status'] == 'error':
                                st.error(f"Lỗi: {info['error']}")
                            
                            st.divider()
                    
                    st.info("🔬 Files được xử lý với hệ thống cơ bản:\n"
                            "- Hỗ trợ PDF, DOCX, TXT, MD\n" 
                            "- Xử lý text và metadata\n"
                            "- Chunking thông minh")
                    
                else:
                    st.error("❌ Không có chunks nào được tạo")
                    
            except Exception as e:
                st.error(f"❌ Lỗi xử lý: {str(e)}")
                st.write("Chi tiết lỗi:", str(e))

    st.subheader("Hỏi đáp")
    question = st.text_input("Câu hỏi của bạn")
    if st.button("Hỏi") and question:
        try:
            graph = build_graph()
            state = RAGState(question=question)
            with st.spinner("Đang tạo câu trả lời..."):
                result = graph.invoke(state)
            
            st.markdown("**Câu trả lời:**")
            st.write(result["answer"])
            
            # Get context documents
            docs = similarity_search(question, k=5)
            
            # Show context
            if docs:
                st.markdown("**Ngữ cảnh được sử dụng:**")
                for i, doc in enumerate(docs):
                    with st.expander(f"Document {i+1} - {doc.metadata.get('source', 'Unknown')}"):
                        st.write(doc.page_content)
                        st.caption(f"Metadata: {doc.metadata}")
            
        except Exception as e:
            st.error(f"❌ Lỗi khi tạo câu trả lời: {str(e)}")
            st.write("Chi tiết lỗi:", str(e))


if __name__ == "__main__":
    app()
