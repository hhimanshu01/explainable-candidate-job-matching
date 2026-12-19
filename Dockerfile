FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md ./
COPY src ./src
COPY tests ./tests
COPY examples ./examples
COPY data ./data
ENV PYTHONPATH=/app/src

# Default: run the test suite. Override with e.g.
#   docker run IMAGE python -m talent_matcher.cli evaluate --n 1000
CMD ["python", "-m", "pytest", "-q"]
