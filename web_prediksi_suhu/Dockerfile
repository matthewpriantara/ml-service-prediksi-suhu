FROM python:3.9-slim

WORKDIR /app

# Install Python dependencies with exact pinned versions
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files (for standalone deploy such as Hugging Face Spaces,
# ensure rf_seoul_model.model and Bias_correction_ucl.csv are in this directory)
COPY . .

EXPOSE 7860
ENV PORT=7860
ENV HOST=0.0.0.0

CMD ["gunicorn", "--bind", "0.0.0.0:7860", "--workers", "2", "--timeout", "120", "app:app"]
