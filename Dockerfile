FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

ARG UID=1000
ARG GID=1000

WORKDIR /app

RUN groupadd --gid "${GID}" chronicler && \
    useradd --uid "${UID}" --gid "${GID}" --create-home --shell /usr/sbin/nologin chronicler

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /app/requirements.txt

COPY main.py /app/main.py
COPY compare_markdown_sections.py /app/compare_markdown_sections.py
COPY sources.json /app/sources.json

RUN mkdir -p /app/output /app/debug /app/config /app/logs && \
    chown -R chronicler:chronicler /app

USER chronicler

CMD ["python", "main.py"]
