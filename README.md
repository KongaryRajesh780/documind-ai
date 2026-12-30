
## Deployment Architecture

DocuMind AI is containerized using Docker and deployed on AWS EC2.

**Architecture:**

User → Streamlit → PDF Processing → Sentence Transformers → FAISS Retrieval → Gemini API → Answer with Page Citations

## AWS Deployment

| Component | Technology |
|---|---|
| Cloud Provider | AWS |
| Compute | Amazon EC2 (t3.micro) |
| Operating System | Ubuntu |
| Containerization | Docker |
| Web Framework | Streamlit |
| LLM | Google Gemini |
| Embeddings | all-MiniLM-L6-v2 |
| Vector Search | FAISS |
| Memory Optimization | Linux Swap (2 GB) |

## Deployment Challenges and Solution

During deployment, the EC2 instance encountered out-of-memory errors while loading the embedding model. The issue was diagnosed using Docker logs and Linux kernel logs.

The issue was resolved by configuring 2 GB of swap memory on the EC2 instance.

## Deployment Outcome

The application was successfully deployed and accessed through the EC2 public endpoint. PDF uploading, document processing, and question-answering functionality were tested after resolving the memory issue.


## Docker Optimization

- Optimized Docker image using CPU-only PyTorch.
- Reduced Docker image size from 10.7 GB to 2.86 GB.
- Achieved approximately 73.3% image size reduction.
- Configured persistent Hugging Face model caching using Docker volumes.

## AWS Deployment

- Deployed on AWS EC2 (Ubuntu).
- Configured 2 GB swap memory for memory management.
- Automated container restart using Docker restart policy.
- Successfully tested PDF upload, question answering and page citations.

## Live Demo

http://16.113.130.228:8501
