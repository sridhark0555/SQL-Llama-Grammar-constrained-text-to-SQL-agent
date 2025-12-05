# Dockerfile for SQL-Llama SageMaker Deployment

FROM nvidia/cuda:12.1.0-cudnn8-runtime-ubuntu22.04

# Set working directory
WORKDIR /opt/ml

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    git \
    && rm -rf /var/lib/apt/lists/*

# Set Python path
ENV PYTHONUNBUFFERED=TRUE
ENV PYTHONDONTWRITEBYTECODE=TRUE
ENV PATH="/opt/program:${PATH}"

# Install Python dependencies
COPY requirements.txt /opt/program/requirements.txt
RUN pip3 install --no-cache-dir -r /opt/program/requirements.txt

# Install vLLM for optimized inference
RUN pip3 install --no-cache-dir vllm>=0.2.0

# Copy application code
COPY . /opt/program
WORKDIR /opt/program

# Set entrypoint
ENV SAGEMAKER_PROGRAM=deployment/sagemaker/inference.py

# Expose port
EXPOSE 8080

# Run inference server
CMD ["python3", "deployment/sagemaker/inference.py"]

