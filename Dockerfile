# Works on x86-64 and ARM servers. Run scripts/fetch_models.sh first.
ARG BASE=ubuntu:24.04
FROM ${BASE}
WORKDIR /app
# libfribidi: Pillow needs it to shape Persian text.
RUN apt-get update -qq \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends python3 python3-venv ca-certificates libfribidi0 >/dev/null \
 && rm -rf /var/lib/apt/lists/* && python3 -m venv /venv && useradd --uid 10001 --no-create-home ocr
ENV PATH=/venv/bin:$PATH
COPY requirements.lock .
RUN pip install --no-cache-dir --no-compile -r requirements.lock
COPY fonts fonts
COPY models models
COPY ocr_service ocr_service
ENV OCR_HOST=0.0.0.0 OCR_DATA=/data PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 ORT_DISABLE_TELEMETRY=1
USER 10001
EXPOSE 8080
CMD ["python", "-m", "ocr_service"]
