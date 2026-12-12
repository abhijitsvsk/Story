FROM python:3.13-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY story ./story
COPY static ./static
RUN groupadd --system story && useradd --system --gid story story
USER story

ENV STORY_HOST=0.0.0.0
ENV PORT=8000

EXPOSE 8000

CMD ["sh", "-c", "uvicorn story.api:app --host ${STORY_HOST:-0.0.0.0} --port ${PORT:-8000}"]
