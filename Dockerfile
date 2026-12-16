FROM python:3.12-slim

WORKDIR /app

# Copy requirements first to leverage Docker layer caching
COPY requirements.txt .

# --extra-index-url is needed so pip can find the +cpu PyTorch wheels
RUN pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# Copy your API code and model weights into the container
COPY app.py .
COPY resnet18_cats_dogs.pth .

EXPOSE 8000

# 0.0.0.0 binds to all network interfaces so your Windows browser can reach it
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]