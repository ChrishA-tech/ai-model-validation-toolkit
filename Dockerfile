FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir fastapi==0.128.0 uvicorn==0.40.0
COPY --chmod=644 api.py .
RUN mkdir -p reports
COPY --chmod=644 reports/risk.json reports/risk.sha256 reports/validation.pdf reports/
COPY --chmod=755 web/public web/public
USER 10001
EXPOSE 8000
CMD ["uvicorn","api:app","--host","0.0.0.0","--port","8000"]
